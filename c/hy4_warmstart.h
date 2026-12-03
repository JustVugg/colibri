/* hy4_warmstart.h -- Warm-start VRAM/RAM (.coli_usage) & Batched Chunk Prefill
 * for Hy4-Flash (hy_v4_flash).
 *
 * Self-contained C99 header (standard C library + optional OpenMP):
 *   1. Hy4UsageTable: Colibri-compatible .coli_usage expert hit-count table
 *      ([n_layers][n_experts] uint64_t), per-selection recording, atomic save/load
 *      (compatible with route_trace.h headers -1/-2 and legacy headerless files),
 *      and top-N hot-expert ranking with round-robin cold-start fallback.
 *   2. hy4_warmstart_plan: partitions top-N hot experts into VRAM-tier vs RAM-LRU
 *      budgets (zero duplicates) and executes a parallel OpenMP wave preloader
 *      callback preload_fn(ctx, layer, expert, to_vram).
 *   3. hy4_prefill_group_experts: groups a batch of B prompt tokens' top-K routing
 *      decisions into CSR format (exp_offsets[E+1], exp_rows[B*K], exp_weights[B*K])
 *      so each active expert is loaded ONCE per prompt chunk and evaluated as a
 *      batched GEMM over all routed tokens.
 */
#ifndef HY4_WARMSTART_H
#define HY4_WARMSTART_H

#include <errno.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HY4_USAGE_FORMAT_VERSION 1
#define HY4_USAGE_ENGINE_NAME    "hy4_flash"

/* ---------------------------------------------------------------- helpers ---- */

/* FNV-1a 32-bit hash matching route_trace.h's rt_hash(). */
static inline uint32_t hy4_usage_fnv1a(const char *s) {
    uint32_t h = 2166136261u;
    if (!s) return h;
    for (; *s; s++) {
        h ^= (uint8_t)(*s);
        h *= 16777619u;
    }
    return h;
}

static inline int hy4_atomic_replace(const char *tmp_path, const char *dst_path) {
#ifdef _WIN32
    return MoveFileExA(tmp_path, dst_path, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
#else
    return rename(tmp_path, dst_path);
#endif
}

/* ============================================================================
 * 1. Hy4UsageTable -- Colibri-compatible .coli_usage expert hit counts
 * ============================================================================ */

typedef struct {
    int      layer;
    int      expert;
    uint64_t hits;
} Hy4ExpertPair;

typedef struct {
    int       n_layers;
    int       n_experts;
    uint64_t *counts;           /* [n_layers * n_experts] row-major */
    uint8_t  *layer_active;     /* [n_layers] 1 = MoE layer, 0 = dense/inactive */
    uint64_t  total_hits;
    uint32_t  engine_id;
    int       loaded_from_file; /* 1 if hy4_usage_load loaded >= 1 hit */
} Hy4UsageTable;

static inline int hy4_usage_init(Hy4UsageTable *u, int n_layers, int n_experts) {
    if (!u) return -1;
    memset(u, 0, sizeof(*u));
    if (n_layers <= 0 || n_experts <= 0) return -1;

    size_t total = (size_t)n_layers * (size_t)n_experts;
    u->counts = (uint64_t *)calloc(total, sizeof(uint64_t));
    u->layer_active = (uint8_t *)malloc((size_t)n_layers * sizeof(uint8_t));
    if (!u->counts || !u->layer_active) {
        free(u->counts);
        free(u->layer_active);
        memset(u, 0, sizeof(*u));
        return -1;
    }
    memset(u->layer_active, 1, (size_t)n_layers);
    u->n_layers = n_layers;
    u->n_experts = n_experts;
    u->total_hits = 0;
    u->engine_id = hy4_usage_fnv1a(HY4_USAGE_ENGINE_NAME);
    u->loaded_from_file = 0;
    return 0;
}

static inline void hy4_usage_free(Hy4UsageTable *u) {
    if (!u) return;
    free(u->counts);
    free(u->layer_active);
    memset(u, 0, sizeof(*u));
}

static inline void hy4_usage_reset(Hy4UsageTable *u) {
    if (!u || !u->counts) return;
    size_t total = (size_t)u->n_layers * (size_t)u->n_experts;
    memset(u->counts, 0, total * sizeof(uint64_t));
    u->total_hits = 0;
    u->loaded_from_file = 0;
}

/* Mark a dense (non-MoE) layer inactive so it is excluded from usage & warmstart. */
static inline void hy4_usage_set_layer_active(Hy4UsageTable *u, int layer, int active) {
    if (!u || !u->layer_active || layer < 0 || layer >= u->n_layers) return;
    u->layer_active[layer] = active ? 1u : 0u;
    if (!active && u->counts) {
        uint64_t *row = u->counts + (size_t)layer * (size_t)u->n_experts;
        for (int e = 0; e < u->n_experts; e++) {
            u->total_hits -= row[e];
            row[e] = 0;
        }
    }
}

/* Record a single routing selection for (layer, expert). */
static inline void hy4_usage_note(Hy4UsageTable *u, int layer, int expert) {
    if (!u || !u->counts) return;
    if (layer < 0 || layer >= u->n_layers) return;
    if (expert < 0 || expert >= u->n_experts) return;
    if (u->layer_active && !u->layer_active[layer]) return;
    u->counts[(size_t)layer * (size_t)u->n_experts + (size_t)expert]++;
    u->total_hits++;
}

/* Record a batch of top-K routing selections for a layer. */
static inline void hy4_usage_note_batch(Hy4UsageTable *u, int layer,
                                        const int *top_idx, int count) {
    if (!u || !u->counts || !top_idx || count <= 0) return;
    if (layer < 0 || layer >= u->n_layers) return;
    if (u->layer_active && !u->layer_active[layer]) return;
    uint64_t *row = u->counts + (size_t)layer * (size_t)u->n_experts;
    uint64_t added = 0;
    for (int i = 0; i < count; i++) {
        int e = top_idx[i];
        if (e >= 0 && e < u->n_experts) {
            row[e]++;
            added++;
        }
    }
    u->total_hits += added;
}

static inline uint64_t hy4_usage_get(const Hy4UsageTable *u, int layer, int expert) {
    if (!u || !u->counts) return 0;
    if (layer < 0 || layer >= u->n_layers) return 0;
    if (expert < 0 || expert >= u->n_experts) return 0;
    return u->counts[(size_t)layer * (size_t)u->n_experts + (size_t)expert];
}

/* Save Colibri-compatible .coli_usage file atomically via <path>.tmp + replace.
 * Format matches route_trace.h:
 *   -1 <n_layers> <n_experts>
 *   -2 <format_version> <engine_id>
 *   <layer> <expert> <count>   (sparse, non-zero only)
 * An all-zero table writes a 0-byte file (matching route_trace.h convention).
 * Returns 0 on success, -1 on error. */
static inline int hy4_usage_save(const Hy4UsageTable *u, const char *path) {
    if (!u || !u->counts || !path || !*path) return -1;

    char tmp[2100];
    int tl = snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (tl < 0 || tl >= (int)sizeof(tmp)) return -1;

    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;

    uint64_t nz = 0;
    for (int l = 0; l < u->n_layers; l++) {
        if (u->layer_active && !u->layer_active[l]) continue;
        const uint64_t *row = u->counts + (size_t)l * (size_t)u->n_experts;
        for (int e = 0; e < u->n_experts; e++) {
            if (row[e] > 0) nz++;
        }
    }

    if (nz > 0) {
        fprintf(f, "-1 %d %d\n", u->n_layers, u->n_experts);
        fprintf(f, "-2 %d %" PRIu32 "\n", HY4_USAGE_FORMAT_VERSION, u->engine_id);
        for (int l = 0; l < u->n_layers; l++) {
            if (u->layer_active && !u->layer_active[l]) continue;
            const uint64_t *row = u->counts + (size_t)l * (size_t)u->n_experts;
            for (int e = 0; e < u->n_experts; e++) {
                if (row[e] > 0) {
                    fprintf(f, "%d %d %" PRIu64 "\n", l, e, row[e]);
                }
            }
        }
    }

    int failed = ferror(f) != 0;
    if (fclose(f) != 0) failed = 1;
    if (failed) {
        remove(tmp);
        return -1;
    }
    if (hy4_atomic_replace(tmp, path) != 0) {
        remove(tmp);
        return -1;
    }
    return 0;
}

/* Load Colibri-compatible .coli_usage file into u (accumulates into existing counts).
 * Accepts both v1 headered files (-1/-2) and legacy headerless text files.
 * If ignore_engine_id == 0, rejects files written by a different engine_id.
 * Returns total hits loaded (>= 0), or -1 if file is absent, unreadable, or invalid. */
static inline int64_t hy4_usage_load_ex(Hy4UsageTable *u, const char *path,
                                        int ignore_engine_id) {
    if (!u || !u->counts || !path || !*path) return -1;

    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    /* Reject inkling binary IKU1 magic ("IKU1" = 0x31554B49) */
    uint32_t magic = 0;
    if (fread(&magic, sizeof(magic), 1, f) == 1 && magic == 0x31554B49u) {
        fclose(f);
        return -1;
    }
    rewind(f);

    int64_t loaded = 0;
    int f1 = 0, f2 = 0;
    uint64_t f3 = 0;
    while (fscanf(f, "%d %d %" SCNu64, &f1, &f2, &f3) == 3) {
        if (f1 == -1) {
            if (f2 != u->n_layers || f3 != (uint64_t)u->n_experts) {
                fclose(f);
                return -1;
            }
            continue;
        }
        if (f1 == -2) {
            if (f2 > HY4_USAGE_FORMAT_VERSION) {
                fclose(f);
                return -1;
            }
            if (!ignore_engine_id && (uint32_t)f3 != u->engine_id) {
                fclose(f);
                return -1;
            }
            continue;
        }
        if (f1 < 0) continue; /* future negative header records */
        if (f1 >= u->n_layers || f2 < 0 || f2 >= u->n_experts) continue;
        if (u->layer_active && !u->layer_active[f1]) continue;
        if (f3 == 0) continue;

        u->counts[(size_t)f1 * (size_t)u->n_experts + (size_t)f2] += f3;
        u->total_hits += f3;
        loaded += (int64_t)f3;
    }

    fclose(f);
    if (loaded > 0) u->loaded_from_file = 1;
    return loaded;
}

static inline int64_t hy4_usage_load(Hy4UsageTable *u, const char *path) {
    return hy4_usage_load_ex(u, path, 0);
}

static int hy4_pair_cmp_desc(const void *a, const void *b) {
    const Hy4ExpertPair *pa = (const Hy4ExpertPair *)a;
    const Hy4ExpertPair *pb = (const Hy4ExpertPair *)b;
    if (pa->hits != pb->hits) return (pa->hits < pb->hits) ? 1 : -1;
    if (pa->layer != pb->layer) return (pa->layer < pb->layer) ? -1 : 1;
    if (pa->expert != pb->expert) return (pa->expert < pb->expert) ? -1 : 1;
    return 0;
}

/* Return up to max_pairs hottest (layer, expert) pairs sorted by descending heat.
 * - If u has zero recorded hits (cold start / missing .coli_usage), falls back to
 *   round-robin across active layers: (l0,0), (l1,0), ..., (l0,1), (l1,1), ...
 * - If u has fewer non-zero experts than max_pairs, emits all non-zero experts first
 *   (sorted by descending hits), then fills remaining slots in round-robin order
 *   across active layers without duplicates.
 * Returns number of pairs written to out_pairs. */
static inline int hy4_usage_top_hot(const Hy4UsageTable *u,
                                    Hy4ExpertPair *out_pairs,
                                    int max_pairs) {
    if (!u || !u->counts || !out_pairs || max_pairs <= 0) return 0;

    int active_layers = 0;
    for (int l = 0; l < u->n_layers; l++) {
        if (!u->layer_active || u->layer_active[l]) active_layers++;
    }
    if (active_layers == 0 || u->n_experts <= 0) return 0;

    int64_t max_possible = (int64_t)active_layers * (int64_t)u->n_experts;
    int want = ((int64_t)max_pairs > max_possible) ? (int)max_possible : max_pairs;

    /* Pure cold-start round-robin fallback when no usage history exists. */
    if (u->total_hits == 0) {
        int out_n = 0;
        for (int e = 0; e < u->n_experts && out_n < want; e++) {
            for (int l = 0; l < u->n_layers && out_n < want; l++) {
                if (u->layer_active && !u->layer_active[l]) continue;
                out_pairs[out_n].layer = l;
                out_pairs[out_n].expert = e;
                out_pairs[out_n].hits = 0;
                out_n++;
            }
        }
        return out_n;
    }

    /* Collect all non-zero (layer, expert) entries and sort descending by hits. */
    size_t nz = 0;
    for (int l = 0; l < u->n_layers; l++) {
        if (u->layer_active && !u->layer_active[l]) continue;
        const uint64_t *row = u->counts + (size_t)l * (size_t)u->n_experts;
        for (int e = 0; e < u->n_experts; e++) {
            if (row[e] > 0) nz++;
        }
    }

    Hy4ExpertPair *hot = NULL;
    if (nz > 0) {
        hot = (Hy4ExpertPair *)malloc(nz * sizeof(Hy4ExpertPair));
        if (!hot) return 0;
        size_t idx = 0;
        for (int l = 0; l < u->n_layers; l++) {
            if (u->layer_active && !u->layer_active[l]) continue;
            const uint64_t *row = u->counts + (size_t)l * (size_t)u->n_experts;
            for (int e = 0; e < u->n_experts; e++) {
                if (row[e] > 0) {
                    hot[idx].layer = l;
                    hot[idx].expert = e;
                    hot[idx].hits = row[e];
                    idx++;
                }
            }
        }
        qsort(hot, nz, sizeof(Hy4ExpertPair), hy4_pair_cmp_desc);
    }

    int out_n = ((int64_t)nz < (int64_t)want) ? (int)nz : want;
    if (out_n > 0) {
        memcpy(out_pairs, hot, (size_t)out_n * sizeof(Hy4ExpertPair));
    }
    free(hot);

    /* Fill any remaining budget with zero-hit experts in round-robin order. */
    if (out_n < want) {
        for (int e = 0; e < u->n_experts && out_n < want; e++) {
            for (int l = 0; l < u->n_layers && out_n < want; l++) {
                if (u->layer_active && !u->layer_active[l]) continue;
                if (u->counts[(size_t)l * (size_t)u->n_experts + (size_t)e] > 0) continue;
                out_pairs[out_n].layer = l;
                out_pairs[out_n].expert = e;
                out_pairs[out_n].hits = 0;
                out_n++;
            }
        }
    }

    return out_n;
}

/* ============================================================================
 * 2. hy4_warmstart_plan -- VRAM + RAM-LRU tier partitioning & OpenMP wave loader
 * ============================================================================ */

typedef int (*hy4_preload_fn)(void *ctx, int layer, int expert, int to_vram);

typedef struct {
    int      layer;
    int      expert;
    uint64_t hits;
    int      to_vram; /* 1 = VRAM tier, 0 = RAM-LRU tier */
} Hy4WarmstartItem;

typedef struct {
    int vram_planned;
    int ram_planned;
    int vram_loaded;
    int ram_loaded;
    int failed;
    int used_fallback; /* 1 if cold-start round-robin fallback was used */
} Hy4WarmstartStats;

/* Build the partitioned warmstart schedule without executing callbacks.
 * VRAM receives the top vram_budget_slots hottest experts; RAM-LRU receives the
 * next ram_budget_slots hottest experts (strictly disjoint, zero duplicates).
 * Returns total items written to out_items (up to vram_budget_slots + ram_budget_slots). */
static inline int hy4_warmstart_partition(const Hy4UsageTable *u,
                                          int vram_budget_slots,
                                          int ram_budget_slots,
                                          Hy4WarmstartItem *out_items,
                                          int max_items) {
    if (!u || !out_items || max_items <= 0) return 0;
    if (vram_budget_slots < 0) vram_budget_slots = 0;
    if (ram_budget_slots < 0) ram_budget_slots = 0;

    int total_budget = vram_budget_slots + ram_budget_slots;
    if (total_budget == 0) return 0;
    if (total_budget > max_items) total_budget = max_items;

    Hy4ExpertPair *pairs = (Hy4ExpertPair *)malloc((size_t)total_budget * sizeof(Hy4ExpertPair));
    if (!pairs) return 0;

    int n_hot = hy4_usage_top_hot(u, pairs, total_budget);
    int n_vram = (n_hot < vram_budget_slots) ? n_hot : vram_budget_slots;
    int n_ram = n_hot - n_vram;
    if (n_ram > ram_budget_slots) n_ram = ram_budget_slots;

    int total = n_vram + n_ram;
    for (int i = 0; i < n_vram; i++) {
        out_items[i].layer   = pairs[i].layer;
        out_items[i].expert  = pairs[i].expert;
        out_items[i].hits    = pairs[i].hits;
        out_items[i].to_vram = 1;
    }
    for (int i = 0; i < n_ram; i++) {
        int dst = n_vram + i;
        out_items[dst].layer   = pairs[n_vram + i].layer;
        out_items[dst].expert  = pairs[n_vram + i].expert;
        out_items[dst].hits    = pairs[n_vram + i].hits;
        out_items[dst].to_vram = 0;
    }

    free(pairs);
    return total;
}

/* Partition top-N hot experts into VRAM-tier vs RAM-LRU budgets and execute
 * preload_fn(ctx, layer, expert, to_vram) in parallel OpenMP waves so both
 * VRAM and RAM warm concurrently at startup.
 * - preload_fn should return >= 0 on success, < 0 on failure, and must be
 *   thread-safe when called concurrently across a wave.
 * - If preload_fn == NULL, computes the plan and populates out_stats (dry run).
 * - If wave_size <= 0, defaults to 16.
 * Returns total experts successfully loaded (or planned if preload_fn == NULL),
 * or -1 on allocation/argument error. */
static inline int hy4_warmstart_plan(const Hy4UsageTable *u,
                                     int vram_budget_slots,
                                     int ram_budget_slots,
                                     int wave_size,
                                     hy4_preload_fn preload_fn,
                                     void *ctx,
                                     Hy4WarmstartStats *out_stats) {
    Hy4WarmstartStats st;
    memset(&st, 0, sizeof(st));
    if (!u || !u->counts) {
        if (out_stats) *out_stats = st;
        return -1;
    }
    if (vram_budget_slots < 0) vram_budget_slots = 0;
    if (ram_budget_slots < 0) ram_budget_slots = 0;
    if (wave_size <= 0) wave_size = 16;

    st.used_fallback = (u->total_hits == 0) ? 1 : 0;

    int total_budget = vram_budget_slots + ram_budget_slots;
    if (total_budget == 0) {
        if (out_stats) *out_stats = st;
        return 0;
    }

    Hy4WarmstartItem *plan =
        (Hy4WarmstartItem *)malloc((size_t)total_budget * sizeof(Hy4WarmstartItem));
    if (!plan) {
        if (out_stats) *out_stats = st;
        return -1;
    }

    int total = hy4_warmstart_partition(u, vram_budget_slots, ram_budget_slots,
                                        plan, total_budget);
    int n_vram = 0, n_ram = 0;
    for (int i = 0; i < total; i++) {
        if (plan[i].to_vram) n_vram++;
        else n_ram++;
    }
    st.vram_planned = n_vram;
    st.ram_planned = n_ram;

    if (!preload_fn || total == 0) {
        free(plan);
        if (out_stats) *out_stats = st;
        return total;
    }

    /* Interleave VRAM and RAM items so every wave warms both tiers in parallel
     * while preserving the exact VRAM/RAM tier assignment. */
    Hy4WarmstartItem *schedule =
        (Hy4WarmstartItem *)malloc((size_t)total * sizeof(Hy4WarmstartItem));
    if (!schedule) {
        free(plan);
        if (out_stats) *out_stats = st;
        return -1;
    }

    int vi = 0, ri = n_vram, si = 0;
    while (vi < n_vram || ri < total) {
        if (vi < n_vram) schedule[si++] = plan[vi++];
        if (ri < total)  schedule[si++] = plan[ri++];
    }
    free(plan);

    int vram_ok = 0, ram_ok = 0, n_fail = 0;
    for (int base = 0; base < total; base += wave_size) {
        int end = base + wave_size;
        if (end > total) end = total;

        int w_vram_ok = 0, w_ram_ok = 0, w_fail = 0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:w_vram_ok, w_ram_ok, w_fail)
#endif
        for (int i = base; i < end; i++) {
            const Hy4WarmstartItem it = schedule[i];
            int rc = preload_fn(ctx, it.layer, it.expert, it.to_vram);
            if (rc >= 0) {
                if (it.to_vram) w_vram_ok++;
                else            w_ram_ok++;
            } else {
                w_fail++;
            }
        }
        vram_ok += w_vram_ok;
        ram_ok  += w_ram_ok;
        n_fail  += w_fail;
    }

    free(schedule);

    st.vram_loaded = vram_ok;
    st.ram_loaded  = ram_ok;
    st.failed      = n_fail;
    if (out_stats) *out_stats = st;
    return vram_ok + ram_ok;
}

/* ============================================================================
 * 3. hy4_prefill_group_experts -- CSR expert grouping for batched chunk prefill
 * ============================================================================ */

/* Group a batch of B prompt tokens' top-K routing decisions into CSR format
 * keyed by expert_id in [0, E):
 *   - For each expert e in [0, E), its routed tokens occupy indices
 *     p in [exp_offsets[e], exp_offsets[e + 1]):
 *       token_idx = exp_rows[p]     (in [0, B), ascending within each expert)
 *       weight    = exp_weights[p]
 *   - Out-of-range expert IDs (< 0 or >= E) are safely ignored.
 *   - If active_experts != NULL (array of size E), fills active_experts[0..n_active-1]
 *     with the ascending list of expert IDs that received >= 1 token.
 *
 * Returns n_active (number of distinct active experts in this chunk), or -1 on error. */
static inline int hy4_prefill_group_experts(const int *top_idx,
                                            const float *top_w,
                                            int B,
                                            int K,
                                            int E,
                                            int *exp_offsets,
                                            int *exp_rows,
                                            float *exp_weights,
                                            int *active_experts) {
    if (E < 0 || B < 0 || K < 0 || !exp_offsets) return -1;
    if (E == 0) {
        exp_offsets[0] = 0;
        return 0;
    }
    if (B == 0 || K == 0) {
        memset(exp_offsets, 0, (size_t)(E + 1) * sizeof(int));
        return 0;
    }
    if (!top_idx || !top_w || !exp_rows || !exp_weights) return -1;

    /* Pass 1: histogram routed tokens per expert. */
    memset(exp_offsets, 0, (size_t)(E + 1) * sizeof(int));
    for (int b = 0; b < B; b++) {
        const int *row_idx = top_idx + (size_t)b * (size_t)K;
        for (int k = 0; k < K; k++) {
            int e = row_idx[k];
            if (e >= 0 && e < E) {
                exp_offsets[e + 1]++;
            }
        }
    }

    /* Pass 2: exclusive prefix sum + optional compact active_experts list. */
    int n_active = 0;
    int running = 0;
    for (int e = 0; e < E; e++) {
        int cnt = exp_offsets[e + 1];
        exp_offsets[e] = running;
        if (cnt > 0) {
            if (active_experts) active_experts[n_active] = e;
            n_active++;
        }
        running += cnt;
    }
    exp_offsets[E] = running;

    /* Pass 3: scatter (token_row, weight) into CSR slots. */
    int stack_cursor[1024];
    int *cursor = stack_cursor;
    if (E > 1024) {
        cursor = (int *)malloc((size_t)E * sizeof(int));
        if (!cursor) return -1;
    }
    memcpy(cursor, exp_offsets, (size_t)E * sizeof(int));

    for (int b = 0; b < B; b++) {
        const int *row_idx = top_idx + (size_t)b * (size_t)K;
        const float *row_w = top_w + (size_t)b * (size_t)K;
        for (int k = 0; k < K; k++) {
            int e = row_idx[k];
            if (e >= 0 && e < E) {
                int pos = cursor[e]++;
                exp_rows[pos]    = b;
                exp_weights[pos] = row_w[k];
            }
        }
    }

    if (cursor != stack_cursor) free(cursor);
    return n_active;
}

/* Convenience helper: gather B_e token input vectors for one active expert
 * into a contiguous [B_e, dim] buffer for batched GEMM. */
static inline void hy4_prefill_gather_rows(const float *src_batch,
                                           int dim,
                                           const int *exp_rows,
                                           int start,
                                           int end,
                                           float *dst_contig) {
    int count = end - start;
    for (int i = 0; i < count; i++) {
        int b = exp_rows[start + i];
        memcpy(dst_contig + (size_t)i * (size_t)dim,
               src_batch + (size_t)b * (size_t)dim,
               (size_t)dim * sizeof(float));
    }
}

/* Convenience helper: weighted scatter-add of one active expert's batched
 * output [B_e, dim] back into the chunk output accumulator [B, dim]. */
static inline void hy4_prefill_scatter_add(float *dst_batch,
                                           int dim,
                                           const float *src_contig,
                                           const int *exp_rows,
                                           const float *exp_weights,
                                           int start,
                                           int end) {
    int count = end - start;
    for (int i = 0; i < count; i++) {
        int b = exp_rows[start + i];
        float w = exp_weights[start + i];
        float *dst = dst_batch + (size_t)b * (size_t)dim;
        const float *src = src_contig + (size_t)i * (size_t)dim;
        for (int d = 0; d < dim; d++) {
            dst[d] += w * src[d];
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* HY4_WARMSTART_H */
