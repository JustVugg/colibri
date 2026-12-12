/* ergo_vktier.h -- Ergo's routed experts on a Vulkan device (COLI_VULKAN=1), ergo.c's CUDA expert
 * tier (gt_*) on backend_vulkan.c's expert batch.
 *
 * Slots on the device for whole experts, up and down as they sit in RAM: a GGUF's blocks (fmt 100 + the
 * ggml type) or the release's MXFP4 (fmt 7, its ue8m0 scales as the f32 powers of two they are). An
 * Ergo expert has no gate: hidden = relu(up(x))^2, the batch's COLI_VK_ACT_RELU2, each expert made with
 * its up tensor in the gate's place, which the batch does not read. Its RMSNorm stays where the CPU's
 * experts have it, on the rows the batch hands back (moe_cpu).
 *
 * The slots fill at startup with the GGUF's calibrated order (then the first experts), what the dense
 * matrices leave of the device less ERGO_VK_RESERVE_MB (512) for the batch's scratch; the last
 * ERGO_VK_STREAM_SLOTS (16) of them are a ring the others stream through. A step's experts the device
 * holds are its (no RAM, no disk); of the others, a share is copied into the ring's least recently used
 * slots and computed there by a thread of its own, while the CPU computes the rest with one thread
 * fewer. One batch takes the residents and a slot's worth of the streamed ones; a ring smaller than
 * the share runs again once the batch is back. The share follows which side waited, apart for a
 * decode (16 rows or fewer) and a prompt block. A batch the device could not run goes to the CPU.
 *
 * Vulkan calls: the engine thread's, but for the split, when the engine thread computes CPU experts
 * only and the tier's thread is the one that calls (backend rule: one at a time). */
#ifndef ERGO_VKTIER_H
#define ERGO_VKTIER_H
#ifdef COLI_VULKAN
#include <pthread.h>

typedef struct { ColiVkTensor *up, *down; ColiVkExpert *ex; int key; uint64_t used, batch; } VSlot;   /* key: layer * experts + expert, -1 */
typedef struct {
    VSlot *s; int n, nfix;
    int *map;                    /* [layers * experts]: the slot, -1 */
    int fmt[2], gs, type[2];     /* the slots' formats (up, down), their group size and the ggml types (-1: MXFP4) */
    float share[2];              /* of a group's non-resident experts the device streams: decode, prompt */
    int cpu_threads;
    uint64_t clock, res_hits, streamed, stream_bytes, fails, batches;
    double gpu_ms, cpu_ms, wait_ms, dev_ms;
} VTier;
static VTier g_vt;

static int vt_has(int li, int e, int E) { return g_vt.n && g_vt.map[li * E + e] >= 0; }

/* the MXFP4 release's ue8m0 scales of matrix k as the f32 powers of two they are (fmt 7's) */
static void vt_scales(Model *m, const Slot *src, int k, float *sc) {
    const int I = k ? m->c.moe_inter : m->c.hidden, O = k ? m->c.hidden : m->c.moe_inter;
    const uint8_t *e8 = src->part[2 * k + 1];
    const size_t n = (size_t)O * (size_t)(I / 32);
    for (size_t i = 0; i < n; i++) { const uint32_t u = (uint32_t)e8[i] << 23; memcpy(&sc[i], &u, 4); }
}
/* matrix k (0 up [MI x H], 1 down [H x MI]) of the expert in RAM slot src into a new tensor of the
 * tier's pool, then commit (staged uploads) */
static int vt_fill(Model *m, ColiVkTensor **t, const Slot *src, int k) {
    Cfg *c = &m->c;
    const int I = k ? c->moe_inter : c->hidden, O = k ? c->hidden : c->moe_inter;
    const uint8_t *codes = m->gx ? src->part[k] : src->part[2 * k], *e8 = m->gx ? NULL : src->part[2 * k + 1];
    const size_t rb = m->gx ? (size_t)gq_row_bytes(g_vt.type[k], I) : (size_t)I / 2;
    uint8_t *rows; size_t stride; float *sc;
    if (!coli_vk_tier_tensor(t, g_vt.fmt[k], I, O, g_vt.gs, &rows, &stride, &sc)) return 0;
    if (stride == rb) memcpy(rows, codes, rb * (size_t)O);
    else for (int o = 0; o < O; o++) memcpy(rows + (size_t)o * stride, codes + (size_t)o * rb, rb);
    if (e8) vt_scales(m, src, k, sc); else sc[0] = 1.0f;
    return 1;
}
static int vt_load(Model *m, VSlot *v, const Slot *src) {
    if (!vt_fill(m, &v->up, src, 0) || !vt_fill(m, &v->down, src, 1)) return 0;
    ColiVkTensor *t[2] = {v->up, v->down};
    return coli_vk_tensor_commit(t, 2);
}
/* n streamed experts' bytes from their RAM slots into their device slots, in one upload: the device copies
 * from the RAM slots' pages where it can import them (staged uploads), else through the uploader */
static int vt_stream(Model *m, VSlot *const *v, const Slot *const *src, int n, float *sc) {
    ColiVkTensor *t[2 * 64]; const void *w[2 * 64]; const float *s[2 * 64];
    const size_t su = m->gx ? 0 : (size_t)m->c.moe_inter * (m->c.hidden / 32), sd = m->gx ? 0 : (size_t)m->c.hidden * (m->c.moe_inter / 32);
    for (int i = 0; i < n; i++) {
        t[2 * i] = v[i]->up; t[2 * i + 1] = v[i]->down;
        w[2 * i] = m->gx ? src[i]->part[0] : src[i]->part[0]; w[2 * i + 1] = m->gx ? src[i]->part[1] : src[i]->part[2];
        s[2 * i] = s[2 * i + 1] = NULL;
        if (!m->gx) {
            float *a = sc + (size_t)i * (su + sd);
            vt_scales(m, src[i], 0, a); vt_scales(m, src[i], 1, a + su);
            s[2 * i] = a; s[2 * i + 1] = a + su;
        }
    }
    return coli_vk_tensor_overwrite_n(t, w, s, 2 * n);
}

static void vt_init(Model *m) {
    Cfg *c = &m->c;
    if (g_gpu != 2 || env_int("ERGO_GPU_EXPERTS", 1) == 0) return;
    const int H = c->hidden, MI = c->moe_inter;
    if (m->gx) {
        int tu = -1, td = -1;
        for (int li = 0; li < c->n_layers; li++) {
            if (!c->moe[li]) continue;
            if (tu < 0) { tu = m->gx_t[2 * li]; td = m->gx_t[2 * li + 1]; }
            else if (tu != m->gx_t[2 * li] || td != m->gx_t[2 * li + 1]) {
                fprintf(stderr, "[ergo] Vulkan expert tier off: the layers' experts are of more than one type\n"); return;
            }
        }
        if (tu < 0 || coli_vk_block_elems(100 + tu) <= 0 || coli_vk_block_elems(100 + td) <= 0 ||
            coli_vk_tensor_row_bytes(100 + tu, H) != (size_t)gq_row_bytes(tu, H) ||
            coli_vk_tensor_row_bytes(100 + td, MI) != (size_t)gq_row_bytes(td, MI)) {
            fprintf(stderr, "[ergo] Vulkan expert tier off: no device form for %s / %s\n", gq_type_name(tu), gq_type_name(td)); return;
        }
        g_vt.fmt[0] = 100 + tu; g_vt.fmt[1] = 100 + td; g_vt.gs = 0; g_vt.type[0] = tu; g_vt.type[1] = td;
    } else {
        if (H % 32 || MI % 32) return;
        g_vt.fmt[0] = g_vt.fmt[1] = 7; g_vt.gs = 32; g_vt.type[0] = g_vt.type[1] = -1;
    }
    if (!coli_vk_xb_init(H, MI, COLI_VK_ACT_RELU2, 0.f, 0.f, 0.f)) {
        fprintf(stderr, "[ergo] Vulkan expert tier off: the device's expert batch did not start\n"); return;
    }
    size_t su = 0, sd = 0;
    const size_t eb = coli_vk_tensor_alloc_bytes(g_vt.fmt[0], H, MI, g_vt.gs, &su) + su +
                      coli_vk_tensor_alloc_bytes(g_vt.fmt[1], MI, H, g_vt.gs, &sd) + sd;
    const size_t fb = coli_vk_free_bytes(), reserve = (size_t)env_int("ERGO_VK_RESERVE_MB", 512) << 20;
    int want = fb > reserve + eb ? (int)((fb - reserve) / eb) : 0;
    const char *gb = getenv("ERGO_GPU_EXPERT_GB");
    if (gb && *gb) { int cap = (int)(atof(gb) * 1e9 / (double)eb); if (cap < want) want = cap; }
    if (want > c->n_layers * c->n_experts) want = c->n_layers * c->n_experts;
    if (want < 1) { fprintf(stderr, "[ergo] Vulkan expert tier off: no room on the device past the dense matrices\n"); return; }
    coli_vk_tier_pool_limit((size_t)want * eb);
    g_vt.map = xmalloc((size_t)c->n_layers * c->n_experts * sizeof(int), "device expert map");
    for (int i = 0; i < c->n_layers * c->n_experts; i++) g_vt.map[i] = -1;
    g_vt.s = xcalloc((size_t)want, sizeof(VSlot), "device expert slots");
    g_vt.share[0] = 0.5f; g_vt.share[1] = 0.8f;
    const double t0 = now_s();
    Slot tmp = {0};
    int n = 0, next = 0, scan = 0;
    while (n < want) {
        int key = -1;
        if (next < c->npreload) key = c->preload[next++];
        else {
            while (scan < c->n_layers * c->n_experts && (!c->moe[scan / c->n_experts] || g_vt.map[scan] >= 0)) scan++;
            if (scan >= c->n_layers * c->n_experts) break;
            key = scan++;
        }
        if (key < 0 || key >= c->n_layers * c->n_experts || !c->moe[key / c->n_experts] || g_vt.map[key] >= 0) continue;
        const int li = key / c->n_experts, e = key % c->n_experts;
        const int si = m->cache[li].by_expert ? m->cache[li].by_expert[e] : -1;
        const Slot *src = si >= 0 ? &m->cache[li].s[si] : (expert_read(m, li, e, &tmp), &tmp);
        VSlot *v = &g_vt.s[n];
        if (!vt_load(m, v, src) || !(v->ex = coli_vk_xb_expert(v->up, v->up, v->down))) {
            if (v->up) coli_vk_tensor_free(v->up);
            if (v->down) coli_vk_tensor_free(v->down);
            v->up = v->down = NULL;
            break;
        }
        v->key = key; v->used = 0; g_vt.map[key] = n++;
    }
    compat_aligned_free(tmp.buf);
    g_vt.n = n;
    if (!n) { fprintf(stderr, "[ergo] Vulkan expert tier off: no expert took a slot\n"); return; }
    int ring = env_int("ERGO_VK_STREAM_SLOTS", 16);
    if (ring < 1) ring = 1;
    if (ring > n) ring = n;
    g_vt.nfix = n - ring;
    for (int si = g_vt.nfix; si < n; si++) { if (g_vt.s[si].key >= 0) g_vt.map[g_vt.s[si].key] = -1; g_vt.s[si].key = -1; }
    g_vt.cpu_threads = omp_get_max_threads() - 1;
    if (g_vt.cpu_threads < 1) g_vt.cpu_threads = 1;
    fprintf(stderr, "[ergo] Vulkan expert tier: %d experts on the device (%.2f GB) in %.1f s, %s, and %d slots the "
                    "others stream through beside the CPU's (%d threads then); %.2f GB free on the device (ERGO_GPU_EXPERTS=0: off)\n",
            g_vt.nfix, n * (double)eb / 1e9, now_s() - t0, c->npreload ? "the GGUF's calibrated order first" : "the first experts",
            n - g_vt.nfix, g_vt.cpu_threads, coli_vk_free_bytes() / 1e9);
}

/* the device's half of a group: jobs[] index the group's lists (ids, slots, first); a resident's slot is
 * the device's already, a streamed one's took a ring slot (vslot), its RAM bytes copied there first. A
 * batch takes every job up to the first whose slot it already has. */
typedef struct {
    Model *m; const int *jobs; int nj; Slot *const *slots; const int *vslot; const int *first;
    const float *xg; float *d; int *failed; double ms, dev_ms;
} VWork;
static void *vt_work(void *arg) {
    VWork *w = (VWork *)arg;
    const double t0 = now_s();
    Model *m = w->m;
    const int H = m->c.hidden, SB = 64;   /* streamed experts an upload takes */
    int total = 0;
    for (int k = 0; k < w->nj; k++) total += w->first[w->jobs[k] + 1] - w->first[w->jobs[k]];
    ColiVkExpert **ex = xmalloc((size_t)(w->nj + 1) * sizeof(*ex), "device batch");
    int *rows = xmalloc((size_t)(w->nj + 1) * sizeof(int), "device batch rows"), *bj = xmalloc((size_t)(w->nj + 1) * sizeof(int), "device batch jobs");
    int *sj = xmalloc((size_t)(w->nj + 1) * sizeof(int), "device batch streamed");
    const float **xr = xmalloc((size_t)(total + 1) * sizeof(*xr), "device batch x"), **yr = xmalloc((size_t)(total + 1) * sizeof(*yr), "device batch y");
    float *sc = m->gx ? NULL : xmalloc((size_t)SB * ((size_t)m->c.moe_inter * (H / 32) + (size_t)H * (m->c.moe_inter / 32)) * sizeof(float), "device batch scales");
    for (int k = 0; k < w->nj;) {
        const uint64_t batch = ++g_vt.batches;
        int cnt = 0, nr = 0, ns = 0;
        for (; k < w->nj && ns < SB; k++) {   /* the batch: every job up to the first whose slot it already has */
            const int j = w->jobs[k];
            VSlot *v = &g_vt.s[w->vslot[j]];
            if (v->batch == batch) break;
            v->batch = batch;
            if (w->slots[j]) sj[ns++] = j; else g_vt.res_hits++;
            bj[cnt++] = j;
        }
        if (ns) {   /* the streamed ones' bytes in one upload */
            VSlot *vs[64]; const Slot *src[64];
            for (int i = 0; i < ns; i++) { vs[i] = &g_vt.s[w->vslot[sj[i]]]; src[i] = w->slots[sj[i]]; }
            if (!vt_stream(m, vs, src, ns, sc)) {
                for (int q = 0; q < cnt; q++) w->failed[bj[q]] = 1;
                continue;
            }
            g_vt.streamed += (uint64_t)ns;
            for (int i = 0; i < ns; i++) g_vt.stream_bytes += (uint64_t)coli_vk_tensor_bytes(vs[i]->up) + coli_vk_tensor_bytes(vs[i]->down);
        }
        int c2 = 0;
        for (int q = 0; q < cnt; q++) {
            const int j = bj[q], r = w->first[j + 1] - w->first[j];
            if (!r) continue;
            ex[c2] = g_vt.s[w->vslot[j]].ex; rows[c2] = r; bj[c2++] = j;
            for (int i = 0; i < r; i++) xr[nr++] = w->xg + (size_t)(w->first[j] + i) * H;
        }
        if (!c2) continue;
        double dms = 0;
        if (!coli_vk_xb_issue(ex, rows, c2, xr) || !coli_vk_xb_join(yr, &dms)) {
            for (int q = 0; q < c2; q++) w->failed[bj[q]] = 1;
            continue;
        }
        w->dev_ms += dms;
        for (int q = 0, y = 0; q < c2; q++)
            for (int i = 0; i < rows[q]; i++, y++)
                memcpy(w->d + (size_t)(w->first[bj[q]] + i) * H, yr[y], (size_t)H * sizeof(float));
    }
    free(ex); free(rows); free(bj); free(sj); free(xr); free(yr); free(sc);
    w->ms = (now_s() - t0) * 1e3;
    return NULL;
}

/* gt_split's on the Vulkan device: ids[0..nr) the device's residents (slots NULL), then nb experts with
 * their bytes in RAM; the share the device streams goes to it (in a prompt the ones with the most rows
 * first: its GEMM takes rows the CPU's GEMV does not), the rest to the CPU. */
static void vt_split(Model *m, int li, const int *ids, Slot **slots, int nr, int nb, int n, const int *first,
                     const float *xg, float *u, float *d) {
    const int E = m->c.n_experts, all = nr + nb, phase = n > 16;
    int vslot[4096 + 256], jobs[4096 + 256], cpu[4096 + 256], failed[4096 + 256];
    int nj = 0, nc = 0;
    const uint64_t stamp = ++g_vt.clock;
    for (int j = 0; j < nr; j++) {
        vslot[j] = g_vt.map[li * E + ids[j]];
        g_vt.s[vslot[j]].used = stamp; jobs[nj++] = j;
    }
    int ns = (int)(g_vt.share[phase] * (float)nb + 0.5f);
    int ring[4096 + 256], nring = 0;
    for (int si = g_vt.nfix; si < g_vt.n; si++) if (g_vt.s[si].used < stamp) ring[nring++] = si;
    for (int a = 1; a < nring; a++) {
        int v = ring[a], q = a - 1;
        while (q >= 0 && g_vt.s[ring[q]].used > g_vt.s[v].used) { ring[q + 1] = ring[q]; q--; }
        ring[q + 1] = v;
    }
    if (!nring) ns = 0;
    int order[4096 + 256];
    for (int j = 0; j < nb; j++) order[j] = nr + j;
    if (phase)
        for (int a = 1; a < nb; a++) {
            int v = order[a], rv = first[v + 1] - first[v], q = a - 1;
            while (q >= 0 && first[order[q] + 1] - first[order[q]] < rv) { order[q + 1] = order[q]; q--; }
            order[q + 1] = v;
        }
    for (int k = 0; k < nb; k++) {
        const int j = order[k];
        if (k < ns) {   /* the ring's slots in turn; the last expert a slot takes stays there */
            const int best = ring[k % nring];
            VSlot *v = &g_vt.s[best];
            if (v->key >= 0) g_vt.map[v->key] = -1;
            v->key = li * E + ids[j]; v->used = stamp; g_vt.map[v->key] = best;
            vslot[j] = best; jobs[nj++] = j;
            continue;
        }
        cpu[nc++] = j;
    }
    memset(failed, 0, sizeof(int) * (size_t)all);
    VWork w = {m, jobs, nj, slots, vslot, first, xg, d, failed, 0, 0};
    pthread_t th;
    const int threaded = nj > 0 && nc > 0 && pthread_create(&th, NULL, vt_work, &w) == 0;
    if (nj > 0 && !threaded) vt_work(&w);
    const double t0 = now_s();
    if (nc) cpu_experts(m, li, slots, cpu, nc, first, xg, u, d, threaded ? g_vt.cpu_threads : 0);
    const double tc = (now_s() - t0) * 1e3;
    if (threaded) pthread_join(th, NULL);
    const double tw = (now_s() - t0) * 1e3 - tc;
    g_vt.gpu_ms += w.ms; g_vt.cpu_ms += tc; g_vt.wait_ms += tw > 0 ? tw : 0; g_vt.dev_ms += w.dev_ms;
    if (nj > nr && nc > 0) {
        float *sh = &g_vt.share[phase];
        if (w.ms < 0.85 * tc) *sh += 0.04f; else if (w.ms > 1.15 * tc) *sh -= 0.04f;
        if (*sh < 0.f) *sh = 0.f;
        if (*sh > 1.f) *sh = 1.f;
    }
    /* what the device could not do: the CPU, its bytes into RAM first for a resident */
    int nf = 0, fj[4096 + 256];
    for (int k = 0; k < nj; k++) {
        const int j = jobs[k];
        if (!failed[j]) continue;
        VSlot *v = &g_vt.s[vslot[j]];
        if (v->key >= 0) g_vt.map[v->key] = -1;
        v->key = -1; v->used = 0;
        g_vt.fails++;
        if (!slots[j]) { Slot *one[1]; experts_ensure(m, li, &ids[j], 1, one); slots[j] = one[0]; }
        fj[nf++] = j;
    }
    if (nf) cpu_experts(m, li, slots, fj, nf, first, xg, u, d, 0);
}

static void vt_report(void) {
    if (!g_vt.n) return;
    fprintf(stderr, "[ergo] Vulkan expert tier: %d slots, %llu resident hits, %llu streamed (%.1f GB over the bus), "
                    "%llu batches, %llu failed; device %.2fs (its batches %.2fs), CPU %.2fs, waited %.2fs for the device; "
                    "share decode %.2f, prompt %.2f\n",
            g_vt.n, (unsigned long long)g_vt.res_hits, (unsigned long long)g_vt.streamed, g_vt.stream_bytes / 1e9,
            (unsigned long long)g_vt.batches, (unsigned long long)g_vt.fails, g_vt.gpu_ms / 1e3, g_vt.dev_ms / 1e3,
            g_vt.cpu_ms / 1e3, g_vt.wait_ms / 1e3, g_vt.share[0], g_vt.share[1]);
}
#endif
#endif
