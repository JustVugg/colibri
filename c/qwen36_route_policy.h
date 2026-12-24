/* Qwen3.6 grouped expert placement. Times include packing, transfers, the
 * selected kernels, completion and reduction. Never time a layer twice. */
#ifndef Q36_ROUTE_POLICY_H
#define Q36_ROUTE_POLICY_H
#include <stdlib.h>
#include <string.h>

enum { QR_CPU, QR_HYBRID, QR_GPU, QR_MODES, QR_AUTO, QR_LEGACY };
typedef struct {
    double cost[QR_MODES];
    unsigned samples[QR_MODES];
    int best;
} Q36RouteCost;
typedef struct {
    Q36RouteCost cost[2][3]; /* prompt size, fraction of slots missing */
    unsigned long long layers[QR_MODES], host, resident, staged, fallback;
    double ms[QR_MODES];
} Q36RouteStats;

static inline int q36_route_mode(void) {
    const char *s = getenv("Q36_SYCL_ROUTE");
    if (s && !strcmp(s, "auto")) return QR_AUTO;
    if (s && !strcmp(s, "cpu")) return QR_CPU;
    if (s && !strcmp(s, "hybrid")) return QR_HYBRID;
    if (s && !strcmp(s, "gpu")) return QR_GPU;
    return QR_LEGACY;
}
static inline int q36_route_choose(Q36RouteCost *p, int mode, int misses, int hits) {
    if (mode != QR_AUTO) return mode;
    if (!misses) return QR_HYBRID; /* already on the GPU */
    /* Two observations per viable placement. A fully spilled group has no
     * independent GPU work for hybrid; CPU already measures that choice. */
    for (unsigned round = 0; round < 2; round++)
        for (int i = 0; i < QR_MODES; i++)
            if ((i != QR_HYBRID || hits) && p->samples[i] == round) return i;
    int best = p->best;
    if (!hits && best == QR_HYBRID) best = QR_CPU;
    for (int i = 0; i < QR_MODES; i++)
        if ((i != QR_HYBRID || hits) && p->cost[i] < p->cost[best] * 0.95) best = i;
    return p->best = best;
}
static inline void q36_route_sample(Q36RouteCost *p, int mode, double ms, int rows) {
    if (ms <= 0 || rows < 1) return;
    double t = ms / rows;
    p->cost[mode] = p->samples[mode] ? (p->cost[mode] + t) * 0.5 : t;
    p->samples[mode]++;
}
#endif
