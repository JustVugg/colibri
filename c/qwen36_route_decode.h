/* A host task runs on the same in-order SYCL queue as the ID readback
 * and the sum. The runner thread never waits for a route word. Only
 * stable planar weights are referenced. No tier, device or engine calls. */
#ifndef Q36_ROUTE_DECODE_H
#define Q36_ROUTE_DECODE_H
typedef struct {
    int E, K, D, I, mode, invalid;
    const int *ids;
    const float *w, *x;
    float *out;
    XfExpert *experts;   /* missing gate pointer means device-resident */
    void *scratch;
    unsigned long long calls, hits, pairs, skipped;
    int guard;
    double ms;
} Q36RouteDecode;

static void q36_route_eval(void *arg, int layer) {
    Q36RouteDecode *a = arg;
    int mi[32], any = 0;
    const XfExpert *ex[32];
    const int *ids = a->ids + (size_t)layer * a->K;
    a->calls++;
    /* This buffer is reused across layers. A hit following a miss must
     * contribute exactly zero, even when every expert was skipped. */
    memset(a->out, 0, (size_t)a->D * sizeof(float));
    for (int k = 0; k < a->K; k++) {
        int e = ids[k];
        mi[k] = -1; ex[k] = NULL;
        if (e < 0) continue;
        if (e >= a->E) { a->invalid = 1; return; }
        const XfExpert *p = &a->experts[(size_t)layer * a->E + e];
        if (!p->g4) continue;
        mi[k] = e; ex[k] = p; any++; a->pairs++;
    }
    if (!any) { a->hits++; return; }
    double t0 = tm_now();
    xf_moe_add(a->out, a->x, 1, a->K, a->D, a->I, mi, a->w + (size_t)layer * a->K,
               ex, a->mode, a->scratch);
    a->ms += tm_now() - t0;
}
#endif
