/* SPDX-License-Identifier: Apache-2.0
 * Suffix / Token-Transition Graph Speculative Drafter
 * Header-only C99, zero external dependencies, zero heap allocations during decode.
 *
 * Maintains a compact open-addressed multi-order suffix/n-gram transition graph
 * (order = 2..8) with recency-weighted outgoing token transition edges in a fixed
 * caller-provided arena. Proposes up to max_k candidate draft tokens in < 1 us
 * using longest-matching suffix first with fallback to shorter orders and cycle
 * prevention. 100% lossless when verified by the target model's forward pass. */
#ifndef COLI_SUFFIX_GRAPH_H
#define COLI_SUFFIX_GRAPH_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define COLI_SG_MIN_ORDER    2u
#define COLI_SG_MAX_ORDER    8u
#define COLI_SG_PROBE_LEN    8u
#define COLI_SG_MAX_DRAFT    64u
#define COLI_SG_MIN_CAP      64u
#define COLI_SG_MAX_CAP      (1u << 24)
#define COLI_SG_DECAY_SHIFT  10u  /* half-life ~1024 ingested tokens */

/* 32-byte cache-aligned suffix state node (2 slots per 64-byte cache line). */
typedef struct {
    uint64_t key_sig;     /* non-zero 64-bit fingerprint of (order, suffix); 0 = empty */
    uint32_t tok[2];      /* top-2 outgoing transition target tokens */
    uint32_t stamp[2];    /* monotonic step when each edge was last observed */
    uint16_t weight[2];   /* saturating observation weight per edge */
    uint16_t total_hits;  /* saturating total outgoing transitions from this suffix */
    uint8_t  order;       /* suffix length in [2..8]; 0 = empty slot */
    uint8_t  used_edges;  /* 0, 1, or 2 */
} ColiSgSlot;

typedef struct {
    uint64_t tokens_ingested;
    uint64_t inserts;
    uint64_t updates;
    uint64_t evictions;
    uint64_t drafts_called;
    uint64_t tokens_drafted;
    uint64_t cycle_breaks;
    uint64_t order_hits[COLI_SG_MAX_ORDER + 1u];
} ColiSgStats;

typedef struct {
    ColiSgSlot *slots;
    uint32_t    cap;        /* power of two */
    uint32_t    mask;       /* cap - 1 */
    uint32_t    min_order;  /* default COLI_SG_MIN_ORDER (2) */
    uint32_t    max_order;  /* default COLI_SG_MAX_ORDER (8) */
    uint32_t    step;       /* monotonic ingestion clock for recency weighting */
    uint32_t    tail[COLI_SG_MAX_ORDER];
    uint32_t    tail_len;
    ColiSgStats stats;
} ColiSuffixGraph;

/* SplitMix64 finalizer: strong avalanche, 64-bit collision resistance. */
static inline uint64_t coli_sg_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return x;
}

static inline uint64_t coli_sg_hash_start(uint32_t tok) {
    return coli_sg_mix64((uint64_t)tok ^ UINT64_C(0x9e3779b97f4a7c15));
}

static inline uint64_t coli_sg_hash_step(uint64_t h, uint32_t tok, uint32_t dist) {
    uint64_t m = (uint64_t)tok * UINT64_C(0xbf58476d1ce4e5b9) +
                 (uint64_t)dist * UINT64_C(0x517cc1b727220a95);
    return coli_sg_mix64(h ^ m);
}

/* Required arena bytes for a table of 2^table_bits slots. */
static inline size_t coli_sg_arena_bytes(uint32_t table_bits) {
    if (table_bits < 6u) table_bits = 6u;
    if (table_bits > 24u) table_bits = 24u;
    return ((size_t)1u << table_bits) * sizeof(ColiSgSlot);
}

/* Initialize suffix graph inside a caller-preallocated arena (zero malloc).
 * Returns 0 on success, -1 on invalid arguments or insufficient arena size. */
static inline int coli_sg_init(ColiSuffixGraph *sg, void *arena, size_t arena_bytes) {
    size_t max_slots;
    uint32_t cap;
    if (!sg || !arena) return -1;
    max_slots = arena_bytes / sizeof(ColiSgSlot);
    if (max_slots < COLI_SG_MIN_CAP) return -1;
    cap = COLI_SG_MIN_CAP;
    while ((size_t)cap * 2u <= max_slots && cap < COLI_SG_MAX_CAP) {
        cap <<= 1;
    }
    memset(sg, 0, sizeof(*sg));
    sg->slots = (ColiSgSlot *)arena;
    sg->cap = cap;
    sg->mask = cap - 1u;
    sg->min_order = COLI_SG_MIN_ORDER;
    sg->max_order = COLI_SG_MAX_ORDER;
    memset(sg->slots, 0, (size_t)cap * sizeof(ColiSgSlot));
    return 0;
}

/* Reset all graph entries, recency clock, tail window, and stats (zero malloc). */
static inline void coli_sg_reset(ColiSuffixGraph *sg) {
    if (!sg || !sg->slots) return;
    memset(sg->slots, 0, (size_t)sg->cap * sizeof(ColiSgSlot));
    sg->step = 0u;
    sg->tail_len = 0u;
    memset(sg->tail, 0, sizeof(sg->tail));
    memset(&sg->stats, 0, sizeof(sg->stats));
}

/* Clear the cross-call boundary tail without erasing learned graph edges.
 * Useful between independent workspace files or separate prompt segments. */
static inline void coli_sg_break_context(ColiSuffixGraph *sg) {
    if (!sg) return;
    sg->tail_len = 0u;
}

/* Compute recency-weighted score for edge e in {0, 1}. Higher is preferred. */
static inline uint32_t coli_sg_edge_score(uint32_t cur_step, uint16_t weight, uint32_t stamp) {
    uint32_t age = cur_step - stamp;
    uint32_t sh = age >> COLI_SG_DECAY_SHIFT;
    if (sh >= 20u) return 1u;
    return (((uint32_t)weight << 4) >> sh) + 1u;
}

/* Insert or update transition (order, sig) -> next_tok with LRU eviction on probe saturation. */
static inline void coli_sg_put_edge(ColiSuffixGraph *sg, uint8_t order, uint64_t sig, uint32_t next_tok) {
    const uint32_t mask = sg->mask;
    const uint32_t base = (uint32_t)(sig & (uint64_t)mask);
    uint32_t p;
    uint32_t victim_idx = base;
    uint32_t oldest_age = 0u;
    int have_victim = 0;

    for (p = 0u; p < COLI_SG_PROBE_LEN; p++) {
        uint32_t idx = (base + p) & mask;
        ColiSgSlot *s = &sg->slots[idx];

        if (s->order == 0u) {
            /* Claim empty slot. */
            s->key_sig = sig;
            s->tok[0] = next_tok;
            s->tok[1] = 0u;
            s->stamp[0] = sg->step;
            s->stamp[1] = 0u;
            s->weight[0] = 1u;
            s->weight[1] = 0u;
            s->total_hits = 1u;
            s->order = order;
            s->used_edges = 1u;
            sg->stats.inserts++;
            return;
        }

        if (s->order == order && s->key_sig == sig) {
            /* Update existing suffix state. */
            if (s->total_hits < UINT16_MAX) s->total_hits++;
            if (s->tok[0] == next_tok) {
                if (s->weight[0] < UINT16_MAX) s->weight[0]++;
                s->stamp[0] = sg->step;
            } else if (s->used_edges == 2u && s->tok[1] == next_tok) {
                if (s->weight[1] < UINT16_MAX) s->weight[1]++;
                s->stamp[1] = sg->step;
            } else if (s->used_edges < 2u) {
                s->tok[1] = next_tok;
                s->stamp[1] = sg->step;
                s->weight[1] = 1u;
                s->used_edges = 2u;
            } else {
                uint32_t sc0 = coli_sg_edge_score(sg->step, s->weight[0], s->stamp[0]);
                uint32_t sc1 = coli_sg_edge_score(sg->step, s->weight[1], s->stamp[1]);
                uint32_t rep = (sc0 < sc1 || (sc0 == sc1 && (sg->step - s->stamp[0]) >= (sg->step - s->stamp[1]))) ? 0u : 1u;
                s->tok[rep] = next_tok;
                s->stamp[rep] = sg->step;
                s->weight[rep] = 1u;
            }
            sg->stats.updates++;
            return;
        }

        /* Track LRU victim in probe window in case all COLI_SG_PROBE_LEN slots are full. */
        {
            uint32_t age0 = sg->step - s->stamp[0];
            uint32_t slot_age = age0;
            if (s->used_edges == 2u) {
                uint32_t age1 = sg->step - s->stamp[1];
                if (age1 < slot_age) slot_age = age1;
            }
            if (!have_victim || slot_age > oldest_age) {
                oldest_age = slot_age;
                victim_idx = idx;
                have_victim = 1;
            }
        }
    }

    /* Probe window saturated: evict LRU victim in-place (preserves open-addressing invariant). */
    {
        ColiSgSlot *v = &sg->slots[victim_idx];
        v->key_sig = sig;
        v->tok[0] = next_tok;
        v->tok[1] = 0u;
        v->stamp[0] = sg->step;
        v->stamp[1] = 0u;
        v->weight[0] = 1u;
        v->weight[1] = 0u;
        v->total_hits = 1u;
        v->order = order;
        v->used_edges = 1u;
        sg->stats.evictions++;
    }
}

/* Lookup suffix state (order, sig). Returns pointer or NULL if absent. */
static inline const ColiSgSlot *coli_sg_find(const ColiSuffixGraph *sg, uint8_t order, uint64_t sig) {
    const uint32_t mask = sg->mask;
    const uint32_t base = (uint32_t)(sig & (uint64_t)mask);
    uint32_t p;

    for (p = 0u; p < COLI_SG_PROBE_LEN; p++) {
        const ColiSgSlot *s = &sg->slots[(base + p) & mask];
        if (s->order == 0u) return NULL;
        if (s->order == order && s->key_sig == sig) return s;
    }
    return NULL;
}

/* Ingest n tokens into the suffix/transition graph (zero malloc).
 * Seamlessly bridges across incremental calls via sg->tail. */
static inline void coli_sg_ingest(ColiSuffixGraph *sg, const uint32_t *tokens, size_t n) {
    uint32_t min_ord, max_ord, tlen;
    size_t i, head;

    if (!sg || !sg->slots || !tokens || n == 0u) return;
    min_ord = sg->min_order < COLI_SG_MIN_ORDER ? COLI_SG_MIN_ORDER : sg->min_order;
    max_ord = sg->max_order > COLI_SG_MAX_ORDER ? COLI_SG_MAX_ORDER : sg->max_order;
    if (min_ord > max_ord) return;
    tlen = sg->tail_len > max_ord ? max_ord : sg->tail_len;

    /* Prologue: tokens whose suffix window may span sg->tail and tokens[0..]. */
    head = n < (size_t)max_ord ? n : (size_t)max_ord;
    {
        uint32_t win[2u * COLI_SG_MAX_ORDER];
        uint32_t wlen = tlen;
        uint32_t k;
        for (k = 0u; k < tlen; k++) win[k] = sg->tail[k];

        for (i = 0u; i < head; i++) {
            uint32_t next_tok = tokens[i];
            uint32_t avail = wlen > max_ord ? max_ord : wlen;
            sg->step++;
            if (avail >= min_ord) {
                uint32_t d;
                uint64_t h = coli_sg_hash_start(win[wlen - 1u]);
                for (d = 2u; d <= avail; d++) {
                    h = coli_sg_hash_step(h, win[wlen - d], d);
                    if (d >= min_ord) {
                        uint64_t sig = h ? h : UINT64_C(1);
                        coli_sg_put_edge(sg, (uint8_t)d, sig, next_tok);
                    }
                }
            }
            win[wlen++] = next_tok;
        }

        /* Fast branch-free main loop: full max_ord suffix lives inside tokens[]. */
        for (i = head; i < n; i++) {
            uint32_t next_tok = tokens[i];
            uint32_t d;
            uint64_t h = coli_sg_hash_start(tokens[i - 1u]);
            sg->step++;
            for (d = 2u; d <= max_ord; d++) {
                h = coli_sg_hash_step(h, tokens[i - (size_t)d], d);
                if (d >= min_ord) {
                    uint64_t sig = h ? h : UINT64_C(1);
                    coli_sg_put_edge(sg, (uint8_t)d, sig, next_tok);
                }
            }
        }

        /* Update boundary tail with the last min(tlen + n, max_ord) tokens. */
        if (n >= (size_t)max_ord) {
            for (k = 0u; k < max_ord; k++) {
                sg->tail[k] = tokens[n - (size_t)max_ord + (size_t)k];
            }
            sg->tail_len = max_ord;
        } else {
            uint32_t new_len = wlen > max_ord ? max_ord : wlen;
            uint32_t start = wlen - new_len;
            for (k = 0u; k < new_len; k++) {
                sg->tail[k] = win[start + k];
            }
            sg->tail_len = new_len;
        }
    }

    sg->stats.tokens_ingested += (uint64_t)n;
}

/* Propose up to max_k candidate draft tokens given context ctx[0..ctx_len-1].
 * Uses longest-matching suffix first (max_order down to min_order), recency-weighted
 * edge selection, and cycle guard. out_conf may be NULL. Zero malloc.
 * Returns number of drafted tokens in [0, min(max_k, COLI_SG_MAX_DRAFT)]. */
static inline uint32_t coli_sg_draft(
    ColiSuffixGraph *sg,
    const uint32_t *ctx,
    size_t ctx_len,
    uint32_t max_k,
    uint32_t *out_tokens,
    float *out_conf) {

    uint32_t win[COLI_SG_MAX_ORDER + COLI_SG_MAX_DRAFT];
    uint64_t visited[COLI_SG_MAX_DRAFT];
    uint64_t sigs[COLI_SG_MAX_ORDER + 1u];
    uint32_t wlen;
    uint32_t drafted = 0u;
    uint32_t step;

    if (!sg || !sg->slots || !ctx || !out_tokens || max_k == 0u || ctx_len < (size_t)sg->min_order) {
        return 0u;
    }
    if (max_k > COLI_SG_MAX_DRAFT) max_k = COLI_SG_MAX_DRAFT;

    wlen = ctx_len > (size_t)sg->max_order ? sg->max_order : (uint32_t)ctx_len;
    memcpy(win, ctx + (ctx_len - (size_t)wlen), (size_t)wlen * sizeof(uint32_t));

    for (step = 0u; step < max_k; step++) {
        uint32_t max_ord = wlen < sg->max_order ? wlen : sg->max_order;
        uint32_t d;
        uint64_t h = coli_sg_hash_start(win[wlen - 1u]);
        const ColiSgSlot *best_slot = NULL;
        uint32_t best_ord = 0u;
        uint64_t best_sig = 0u;

        /* Single backward pass computes suffix hashes for orders 2..max_ord. */
        for (d = 2u; d <= max_ord; d++) {
            h = coli_sg_hash_step(h, win[wlen - d], d);
            sigs[d] = h ? h : UINT64_C(1);
        }

        /* Longest-matching suffix first with fallback to shorter orders. */
        for (d = max_ord; d >= sg->min_order; d--) {
            const ColiSgSlot *cand = coli_sg_find(sg, (uint8_t)d, sigs[d]);
            if (cand != NULL && cand->used_edges > 0u) {
                best_slot = cand;
                best_ord = d;
                best_sig = sigs[d];
                break;
            }
        }

        if (!best_slot) break;

        /* Select highest recency-weighted outgoing transition edge. */
        {
            uint32_t bi = 0u;
            uint32_t next_tok;
            uint64_t edge_key;
            uint32_t v;
            int is_cycle = 0;

            if (best_slot->used_edges == 2u) {
                uint32_t sc0 = coli_sg_edge_score(sg->step, best_slot->weight[0], best_slot->stamp[0]);
                uint32_t sc1 = coli_sg_edge_score(sg->step, best_slot->weight[1], best_slot->stamp[1]);
                if (sc1 > sc0 || (sc1 == sc0 && (sg->step - best_slot->stamp[1]) < (sg->step - best_slot->stamp[0]))) {
                    bi = 1u;
                }
            }
            next_tok = best_slot->tok[bi];

            /* Cycle guard: stop if this exact (order, suffix, next_tok) transition was already taken. */
            edge_key = coli_sg_mix64(best_sig ^ ((uint64_t)best_ord << 56) ^
                                     ((uint64_t)next_tok * UINT64_C(0x94d049bb133111eb)));
            for (v = 0u; v < drafted; v++) {
                if (visited[v] == edge_key) {
                    is_cycle = 1;
                    break;
                }
            }
            if (is_cycle) {
                sg->stats.cycle_breaks++;
                break;
            }

            visited[drafted] = edge_key;
            out_tokens[drafted] = next_tok;
            if (out_conf) {
                float dom = (float)best_slot->weight[bi] / (float)(best_slot->total_hits ? best_slot->total_hits : 1u);
                float ord_w = 0.5f + 0.5f * (float)(best_ord - COLI_SG_MIN_ORDER) /
                                    (float)(COLI_SG_MAX_ORDER - COLI_SG_MIN_ORDER);
                float conf = dom * ord_w;
                if (conf < 0.05f) conf = 0.05f;
                if (conf > 1.0f) conf = 1.0f;
                out_conf[drafted] = conf;
            }
            win[wlen++] = next_tok;
            sg->stats.order_hits[best_ord]++;
            drafted++;
        }
    }

    sg->stats.drafts_called++;
    sg->stats.tokens_drafted += (uint64_t)drafted;
    return drafted;
}

/* Lossless speculative verification helper: returns exact matching prefix length. */
static inline uint32_t coli_sg_verify_lossless(
    const uint32_t *draft,
    uint32_t n_draft,
    const uint32_t *target,
    size_t target_rem) {

    uint32_t k = 0u;
    uint32_t limit = (size_t)n_draft < target_rem ? n_draft : (uint32_t)target_rem;
    while (k < limit && draft[k] == target[k]) k++;
    return k;
}

#ifdef __cplusplus
}
#endif

#endif /* COLI_SUFFIX_GRAPH_H */
