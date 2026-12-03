/* expert_ledger.h: which experts to read ahead of a layer, from predictions whose precision is
 * measured as the model runs.
 *
 * An engine that streams its routed experts from the disk can read some of the next layer's
 * before the layer routes: a prediction names them (the next layer's router on this layer's
 * input, the experts the token before chose there). A fixed rule (the first K ranks, N reads at
 * most) reads the same whatever the prediction is worth: too much where it misses, a disk busy
 * with reads that then displace useful cache entries; too little where it is right. The ledger
 * keeps, for each source and rank, how often a prediction was chosen by the layer's own routing
 * (decayed, so it follows the conversation), and orders a layer's candidates by that
 * probability. The engine reads them in that order until the layer arrives, which cancels the
 * reads not begun; a candidate under the floor is not read at all.
 *
 * Every prediction is scored when its layer routes, read or not: the precision is the
 * prediction's, not the reads'. Two sources naming one expert combine as independent evidence
 * (1 - (1 - p1)(1 - p2)).
 *
 * One writer: the engine's thread calls every function; the reader thread only gets the list. */
#ifndef EXPERT_LEDGER_H
#define EXPERT_LEDGER_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EL_SOURCES 2      /* EL_ROUTER: the next layer's router, by rank; EL_REPEAT: the token before's choice there */
#define EL_ROUTER 0
#define EL_REPEAT 1
#define EL_RANKS 16       /* ranks a source scores (a router's top-k; the experts the token before chose) */
#define EL_CAND 48        /* candidates a layer at most */

typedef struct {
    int on, layers, topk;
    float hit[EL_SOURCES][EL_RANKS], seen[EL_SOURCES][EL_RANKS];
    float decay;          /* each resolution's weight on the past: 1 - 1/window */
    float floor;          /* a candidate under this probability is not read */
    /* the predictions of the layer read ahead, scored when it routes */
    int p_layer, p_n;
    int p_eid[EL_CAND]; uint8_t p_src[EL_CAND], p_rank[EL_CAND];
    int *last;            /* [layers][topk]: each layer's experts the last token chose, -1 none */
    unsigned long long scored, hits, planned;
} ExpertLedger;

/* window: resolutions a precision is measured over; floor: the probability a read needs */
static inline int el_init(ExpertLedger *el, int layers, int topk, int window, float floor) {
    memset(el, 0, sizeof *el);
    if (layers < 1 || topk < 1) return 0;
    el->layers = layers; el->topk = topk > EL_RANKS ? EL_RANKS : topk;
    el->last = (int *)malloc((size_t)layers * (size_t)el->topk * sizeof(int));
    if (!el->last) return 0;
    for (int i = 0; i < layers * el->topk; i++) el->last[i] = -1;
    el->decay = window > 1 ? 1.f - 1.f / (float)window : 0.f;
    el->floor = floor;
    el->p_layer = -1;
    /* a prior of a few observations at one half: the first plans read as the fixed rule did */
    for (int s = 0; s < EL_SOURCES; s++)
        for (int r = 0; r < EL_RANKS; r++) { el->seen[s][r] = 4.f; el->hit[s][r] = 2.f; }
    el->on = 1;
    return 1;
}
static inline void el_free(ExpertLedger *el) { free(el->last); el->last = NULL; el->on = 0; }

static inline float el_p(const ExpertLedger *el, int src, int rank) {
    if (rank >= EL_RANKS) rank = EL_RANKS - 1;
    return el->hit[src][rank] / el->seen[src][rank];
}

/* layer's own routing (chosen[0..k)): the predictions made for it scored, its choice kept for the
 * next token's EL_REPEAT */
static inline void el_resolve(ExpertLedger *el, int layer, const int *chosen, int k) {
    if (!el->on || layer < 0 || layer >= el->layers) return;
    if (el->p_layer == layer) {
        for (int i = 0; i < el->p_n; i++) {
            int hit = 0;
            for (int j = 0; j < k && !hit; j++) hit = chosen[j] == el->p_eid[i];
            const int s = el->p_src[i], r = el->p_rank[i];
            el->seen[s][r] = el->seen[s][r] * el->decay + 1.f;
            el->hit[s][r] = el->hit[s][r] * el->decay + (float)hit;
            el->scored++; el->hits += (unsigned long long)hit;
        }
        el->p_n = 0; el->p_layer = -1;
    }
    int *last = el->last + (size_t)layer * el->topk;
    for (int j = 0; j < el->topk; j++) last[j] = j < k ? chosen[j] : -1;
}

/* layer's candidates: the router's ranked prediction (pred[0..npred)) and the experts the token
 * before chose there. Every one is scored when the layer routes; those resident(ctx, eid) does
 * not hold and whose probability clears the floor come out in out[0..return), likeliest first,
 * at most max. */
static inline int el_plan(ExpertLedger *el, int layer, const int *pred, int npred,
                          int (*resident)(void *ctx, int eid), void *ctx, int *out, int max) {
    if (!el->on || layer < 0 || layer >= el->layers) return 0;
    int eid[EL_CAND]; float p[EL_CAND]; int n = 0;
    el->p_layer = layer; el->p_n = 0;
    for (int w = 0; w < 2; w++) {
        const int src = w ? EL_REPEAT : EL_ROUTER;
        const int *list = w ? el->last + (size_t)layer * el->topk : pred;
        const int cnt = w ? el->topk : (npred > EL_RANKS ? EL_RANKS : npred);
        for (int r = 0; r < cnt; r++) {
            const int e = list[r];
            if (e < 0) continue;
            if (el->p_n < EL_CAND) {
                el->p_eid[el->p_n] = e; el->p_src[el->p_n] = (uint8_t)src; el->p_rank[el->p_n] = (uint8_t)r; el->p_n++;
            }
            const float q = el_p(el, src, r);
            int at = -1;
            for (int i = 0; i < n && at < 0; i++) if (eid[i] == e) at = i;
            if (at >= 0) p[at] = 1.f - (1.f - p[at]) * (1.f - q);
            else if (n < EL_CAND) { eid[n] = e; p[n] = q; n++; }
        }
    }
    int m = 0;   /* out[0..m): candidate indices by probability, highest first; resident and too unlikely left out */
    for (int i = 0; i < n && max > 0; i++) {
        if (p[i] < el->floor || (resident && resident(ctx, eid[i]))) continue;
        if (m == max && p[i] <= p[out[m - 1]]) continue;
        int a = m < max ? m++ : max - 1;
        out[a] = i;
        for (; a > 0 && p[out[a]] > p[out[a - 1]]; a--) { int t = out[a]; out[a] = out[a - 1]; out[a - 1] = t; }
    }
    for (int i = 0; i < m; i++) out[i] = eid[out[i]];
    el->planned += (unsigned long long)m;
    return m;
}

#endif
