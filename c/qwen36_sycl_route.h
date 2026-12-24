/* Included by qwen36.c after moe_xf_run. The dense chain has drained the
 * router readback. Its shared expert can still run on the device. */
typedef struct {
    Model *m;
    int layer, rows;
    const float *x, *val;
    float *out;
    const int *idx;
} Q36HostGroup;

static void *q36_host_group(void *arg) {
    Q36HostGroup *g = arg;
    moe_xf_run(g->m, g->layer, g->x, g->rows, g->out, g->idx, g->val);
    return NULL;
}

static void q36_route_batch(Model *m, int layer, const float *x, int S, float *out,
                            const int *idx, const float *val) {
    const int D = q36_eh(&m->c), E = m->c.n_experts, K = m->c.topk, slots = S * K;
    Q36RouteStats *stats = &m->route_stats;
    const double t0 = tm_now();
    int *count = calloc((size_t)E, sizeof(int)), *home = malloc((size_t)E * sizeof(int));
    int *offset = malloc((size_t)E * sizeof(int)), *order = malloc((size_t)E * sizeof(int));
    int *cpu = NULL, *row = NULL;
    float *px = NULL, *py = NULL;
    int misses = 0, hits = 0, nr = 0, groups = 0, done = 0, declined = 0;
    int mode = QR_CPU;
    Q36RouteCost *cost = NULL;
    qt_chain_count_rows(layer, idx, S, K);
    if (!count || !home || !offset || !order) goto host;
    for (int j = 0; j < slots; j++) if (idx[j] >= 0) count[idx[j]]++;
    for (int e = 0; e < E; e++) if (count[e]) {
        home[e] = qt_resident_home(layer, e);
        if (home[e] < 0) misses += count[e]; else hits += count[e];
    }
    cost = &stats->cost[S >= 512][!hits ? 2 : misses * 4 > slots];
    mode = q36_route_choose(cost, q36_route_mode(), misses, hits);
    if (mode == QR_CPU) goto host;
    /* Stable counting sort by home then expert. A nonresident is staged
     * only once, regardless of how many tokens selected it. */
    for (int d = -1; d < qt_chain_devices(); d++) {
        if (d < 0 && mode != QR_GPU) continue;
        for (int e = 0; e < E; e++) if (count[e] && home[e] == d) {
            offset[e] = nr; nr += count[e]; order[groups++] = e;
        }
    }
    if (!nr || (size_t)nr * D > (1u << 26)) goto host;
    cpu = malloc((size_t)slots * sizeof(int));
    row = malloc((size_t)slots * sizeof(int));
    px = malloc((size_t)(nr < QT_SYCL_BATCH_ROWS ? nr : QT_SYCL_BATCH_ROWS) * D * sizeof(float));
    py = malloc((size_t)nr * D * sizeof(float));
    if (!cpu || !row || !px || !py) goto host;
    int *perm = malloc((size_t)nr * sizeof(int));
    if (!perm) goto host;
    for (int j = 0; j < slots; j++) {
        int e = idx[j];
        row[j] = -1; cpu[j] = e;
        if (e < 0 || (home[e] < 0 && mode != QR_GPU)) continue;
        int r = offset[e]++;
        perm[r] = j; row[j] = r; cpu[j] = -1;
    }

    /* Only overlap a cache that cannot evict. The GPU never reads the CPU
     * output or its masked indices until the worker has joined. */
    Q36HostGroup g = {m, layer, S, x, val, out, cpu};
    pthread_t worker;
    int overlap = mode == QR_HYBRID && misses && m->cache[layer].n == E &&
                  !pthread_create(&worker, NULL, q36_host_group, &g);
    for (int a = 0; a < groups;) {
        int rows[64], n = 0, total = 0, e = order[a], stage = home[e] < 0;
        while (a + n < groups && n < 64) {
            int b = order[a+n];
            if (home[b] != home[e] || total + count[b] > QT_SYCL_BATCH_ROWS || (stage && n)) break;
            rows[n++] = count[b]; total += count[b];
        }
        for (int j = 0; j < total; j++)
            memcpy(px + (size_t)j * D, x + (size_t)(perm[done+j] / K) * D, (size_t)D * sizeof(float));
        int ok = qt_sycl_batch(layer, order+a, rows, n, px, py + (size_t)done * D, stage);
        if (ok < 0) {
            if (overlap) pthread_join(worker, NULL);
            fprintf(stderr, "[qwen36] SYCL expert batch failed in layer %d, refusing partial output\n", layer);
            exit(1);
        }
        if (!ok) {
            declined += total;
            for (int j = 0; j < total; j++) row[perm[done+j]] = -1;
        } else if (stage) stats->staged += total;
        else stats->resident += total;
        done += total; a += n;
    }
    free(perm);
    if (overlap) pthread_join(worker, NULL);
    if (declined || (!overlap && mode == QR_HYBRID && misses)) {
        for (int j = 0; j < slots; j++)
            cpu[j] = row[j] < 0 && !(overlap && cpu[j] >= 0) ? idx[j] : -1;
        q36_host_group(&g);
    }
    stats->host += (mode == QR_HYBRID ? misses : 0) + declined;
    stats->fallback += declined;
    /* As in qt_take, add the device contributions in router rank order. */
    for (int j = 0; j < slots; j++) if (row[j] >= 0) {
        float *y = out + (size_t)(j / K) * D;
        const float *z = py + (size_t)row[j] * D;
        for (int d = 0; d < D; d++) y[d] += val[j] * z[d];
    }
    goto finish;
host:
    if (mode != QR_CPU) stats->fallback += nr;
    mode = QR_CPU;
    moe_xf_run(m, layer, x, S, out, idx, val);
    for (int j = 0; j < slots; j++) stats->host += idx[j] >= 0;
finish:
    free(px); free(py); free(cpu); free(row);
    free(count); free(home); free(offset); free(order);
    double ms = tm_now() - t0;
    stats->ms[mode] += ms; stats->layers[mode]++;
    if (cost && misses) q36_route_sample(cost, mode, ms, S);
}
