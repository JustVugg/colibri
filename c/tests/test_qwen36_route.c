/* Exercise the scheduler with deterministic scalar experts and a fake tier.
 * A layer must account for each selected slot once, even on a late decline. */
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../compat.h"
#include "../qwen36_route_policy.h"
#define QT_SYCL_BATCH_ROWS 4096
typedef struct { int n; } LCache;
typedef struct { int hidden, n_experts, topk; } Cfg;
typedef struct { Cfg c; Q36RouteStats route_stats; LCache cache[2]; } Model;
static int q36_eh(Cfg *c) { return c->hidden; }
static double tm_now(void) { static int t; return ++t; }
static int qt_chain_devices(void) { return 2; }
static int qt_resident_home(int layer, int e) { (void)layer; return e % 3 - 1; }
static int counted, decline;
static void qt_chain_count_rows(int l, const int *ids, int S, int K) {
    (void)l; (void)ids; (void)K; counted += S;
}
static void moe_xf_run(Model *m, int l, const float *x, int S, float *y, const int *idx, const float *val) {
    (void)l;
    for (int j = 0; j < S * m->c.topk; j++) if (idx[j] >= 0)
        y[j/m->c.topk] += (idx[j]+1) * x[j/m->c.topk] * val[j];
}
static int qt_sycl_batch(int l, const int *ids, const int *rows, int n, const float *x, float *y, int stage) {
    int home = qt_resident_home(l, ids[0]), p = 0;
    assert(n > 0 && n <= 64 && (home < 0 ? stage && n == 1 : !stage));
    for (int i = 0; i < n; i++) {
        assert(qt_resident_home(l, ids[i]) == home);
        for (int r = 0; r < rows[i]; r++, p++) y[p] = (ids[i]+1) * x[p];
    }
    assert(p <= QT_SYCL_BATCH_ROWS);
    return !(decline && home == 1);
}
#include "../qwen36_sycl_route.h"

typedef struct { const uint8_t *g4; } XfExpert;
static void xf_moe_add(float *out, const float *x, int S, int K, int D, int I, const int *ids,
                       const float *w, const XfExpert **ex, int mode, void *scratch) {
    (void)S; (void)D; (void)I; (void)mode; (void)scratch;
    for (int j = 0; j < K; j++) {
        assert((ids[j] >= 0) == (ex[j] != NULL));
        if (ex[j]) *out += *x * w[j] * *ex[j]->g4;
    }
}
#include "../qwen36_route_decode.h"
int main(void) {
    enum { S = 4096, K = 4, E = 201 };
    static int idx[S*K]; static float x[S], val[S*K], expected[S], y[S];
    Model m = {0}; m.c = (Cfg){1,E,K}; m.cache[0].n = E;
    int slots = 0;
    for (int i = 0; i < S; i++) {
        x[i] = i % 7;
        for (int k = 0; k < K; k++) {
            int j = i*K+k;
            idx[j] = j % 19 ? j % E : -1;
            val[j] = (float)(k+1)/8;
            slots += idx[j] >= 0;
        }
    }
    moe_xf_run(&m, 0, x, S, expected, idx, val);
    const char *names[] = {"cpu", "hybrid", "gpu", "auto"};
    for (int a = 0; a < 4; a++) for (decline = 0; decline < 2; decline++) {
        setenv("Q36_SYCL_ROUTE", names[a], 1);
        memset(y, 0, sizeof y); memset(&m.route_stats, 0, sizeof m.route_stats);
        counted = 0;
        q36_route_batch(&m, 0, x, S, y, idx, val);
        assert(!memcmp(y, expected, sizeof y) && counted == S);
        Q36RouteStats *r = &m.route_stats;
        assert(r->host+r->resident+r->staged == (unsigned)slots);
        if (a == QR_GPU) assert(r->staged && r->resident);
        if (a == QR_HYBRID) assert(r->host && r->resident && !r->staged);
        if (a == QR_HYBRID || a == QR_GPU) assert((r->fallback != 0) == decline);
    }
    uint8_t v = 7; XfExpert ex[6] = {{0}}; ex[1].g4 = &v;
    int ids[] = {1, 0, -1, 0, 1, 2}; float w[] = {2,3,4,5,6,7}, input = 3, out = 42;
    Q36RouteDecode d = {0};
    d.K = d.E = 3; d.D = 1; d.x = &input; d.ids = ids; d.w = w; d.out = &out; d.experts = ex;
    q36_route_eval(&d, 0); assert(out == 42 && d.pairs == 1 && d.hits == 0);
    for (int i = 0; i < 10; i++) q36_route_eval(&d, 1);
    assert(out == 0 && d.calls == 11 && d.hits == 10 && d.pairs == 1 && !d.invalid);
    ids[0] = 3; q36_route_eval(&d, 0); assert(d.invalid);
    puts("PASS qwen36 grouped placements, late fallback, ordered hits after miss");
    return 0;
}
