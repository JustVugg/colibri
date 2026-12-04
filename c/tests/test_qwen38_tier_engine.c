/* The qwen38 engine on the fake CUDA backend, driven through its own main().
 *
 * What the tier's unit test (test_qwen36_tier_fp8.c) cannot see is the
 * engine side: that q38_tier_start() brings the tier up from a real FP8
 * fixture (scale banks resident, LUT published, fmt 8), that the decode loop
 * hands qt_note the slab bytes of native slots only, that the reduced CPU
 * list (mask -> cpu_idx/cpu_rank -> batch load) leaves the arithmetic alone,
 * and that recycling the RAM slot right after qt_note corrupts nothing. The
 * fake backend refuses every issue, so the CPU computes all experts and the
 * oracle tokens/logits must still match exactly; the hit/miss counters pin
 * that residency was consulted anyway. Real-GPU parity is a hardware run.
 *
 * Needs ./qwen38_tiny_fp8 (make qwen38-tiny-fp8-generate). Given a snapshot
 * converted to int4-g64 experts on argv (make qwen38-tiny-int4-check passes
 * ./qwen38_tiny_int4), a third pass checks that the tier declines those
 * experts -- it streams e4m3 bytes only -- and that the engine then computes
 * them on the CPU and reproduces the int4 reference. Given the experts-mxfp4/
 * fixture instead (make qwen38-tiny-mxfp4-check passes ./qwen38_tiny_mxfp4),
 * the third pass brings the tier up in its fmt 7 copy mode and checks the
 * logits: with every group refused they are the CPU run's to the bit; with the
 * fake computing the residents through the engine's own matmul_mxfp4 the tokens
 * are the oracle's and the logits within 1e-6 of the CPU's (the device's rows
 * join the sum after the CPU's), the same bits run to run. Include order as in
 * test_qwen36_tier_int8_engine.c: engine first, then the fake backend, then
 * the tier source, so the tier's statics (G, qs()) are readable here. */
#define main qwen38_main_unused
#include "../qwen38.c"
#undef main

#ifdef _WIN32
#undef unsetenv
#define unsetenv(name) _putenv_s(name, "")
#endif

#include "qwen36_fake_cuda.h"

#include "../qwen36_tier.c"

static int t_fails;
static void tk(int ok, const char *what) {
    if (ok) { printf("  ok   %s\n", what); return; }
    printf("  FAIL %s\n", what);
    t_fails++;
}

/* A file's bytes (a DUMP's last logits); NULL when it cannot be read. */
static float *slurp_f32(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); float *v = NULL; *n = 0;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    if (len > 0 && (v = (float *)malloc((size_t)len)) && fread(v, 1, (size_t)len, f) == (size_t)len) *n = (size_t)len / sizeof(float);
    else { free(v); v = NULL; }
    fclose(f);
    return v;
}
/* max |a - b| over max |b|, or -1 when either file is missing or the lengths differ;
 * *same: the two files hold the same bytes */
static double dump_rel(const char *a, const char *b, int *same) {
    size_t na, nb; float *x = slurp_f32(a, &na), *y = slurp_f32(b, &nb);
    double r = -1;
    *same = 0;
    if (x && y && na == nb && na) {
        double mx = 0, mag = 0;
        for (size_t i = 0; i < na; i++) {
            double d = fabs((double)x[i] - y[i]);
            if (!(d <= mx)) mx = d;   /* a NaN wins */
            if (fabs(y[i]) > mag) mag = fabs(y[i]);
        }
        r = mag > 0 ? mx / mag : mx;
        *same = !memcmp(x, y, na * sizeof(float));
    }
    free(x); free(y);
    return r;
}
/* The fake card computing a group of MXFP4 residents as the engine computes an expert
 * (matmul_mxfp4, silu(gate) * up, down), from the bytes the tier uploaded. */
static float mx_out[QT_MAX_ROWS * 256];
static int mx_groups;
static int mx_compute(ColiCudaTensor *const *g, ColiCudaTensor *const *u, ColiCudaTensor *const *d,
                      int count, const float *x) {
    const int D = g[0]->I, I = g[0]->O;
    float eg[256], eu[256];
    if (D > 256 || I > 256) return 0;
    for (int j = 0; j < count; j++) {
        if (g[j]->fmt != 7 || !g[j]->owned || !u[j]->owned || !d[j]->owned) return 0;
        matmul_mxfp4(eg, x + (size_t)j * D, (const uint8_t *)g[j]->w, (const uint8_t *)g[j]->sc, 1, D, I);
        matmul_mxfp4(eu, x + (size_t)j * D, (const uint8_t *)u[j]->w, (const uint8_t *)u[j]->sc, 1, D, I);
        for (int i = 0; i < I; i++) eg[i] = q38_silu(eg[i]) * eu[i];
        matmul_mxfp4(mx_out + (size_t)j * D, eg, (const uint8_t *)d[j]->w, (const uint8_t *)d[j]->sc, 1, I, D);
    }
    fake_group_out = mx_out; mx_groups++;
    return 1;
}

/* The load's own steps, model_init then q38_tier_start, with the trunk placed on the
 * fake tier: a placed matrix keeps only its int8 rows from then on (its BF16 rows freed
 * at placement, not later in q38_trunk_cpu_int8), and resident_weight_bytes follows.
 * Q38_TRUNK_CPU_INT8=0 (keep_bf16) leaves the BF16 rows and the count alone. */
static void trunk_bf16_at_placement(int keep_bf16) {
    Model m; model_init(&m, "./qwen38_tiny_fp8", 1, 8);
    uint64_t expect = m.resident_weight_bytes;
    q38_tier_start(&m, 1);
    int placed = 0, bf16 = 0, q8 = 0;
    for (int i = 0; i < g_trunk_n; i++) {
        Q38Weight *w = g_trunk[i].w;
        if (!w->gpu) continue;
        placed++; bf16 += w->data != NULL; q8 += w->q8 != NULL;
        if (!keep_bf16) expect = expect - q38_weight_bytes(w) + (uint64_t)w->rows * w->cols + (uint64_t)w->rows * sizeof(float);
    }
    tk(placed > 0 && placed == qt_dense_count(), "model_init + q38_tier_start placed the trunk");
    tk(q8 == placed, "every placed matrix has its int8 rows");
    if (keep_bf16) tk(bf16 == placed, "Q38_TRUNK_CPU_INT8=0: every placed matrix keeps its BF16 rows");
    else tk(bf16 == 0, "every placed matrix's BF16 rows freed at placement");
    tk(m.resident_weight_bytes == expect, "resident_weight_bytes counts int8 rows and scales for what was freed");
    qt_shutdown();
    q38_model_free(&m);
}

int main(int argc, char **argv_in) {
    /* the fixture: 4 layers x 4 experts, hidden 32, inter 8, top-2, all
     * routed experts native e4m3 with one 128x128 block scale per matrix */
    setenv("SNAP", "./qwen38_tiny_fp8", 1);
    setenv("COLI_NO_OMP_TUNE", "1", 1);         /* never re-exec the test binary mid-run */
    unsetenv("Q38_EXPERT_LOWBIT");
    setenv("OMP_NUM_THREADS", "2", 1);
    setenv("NOSTREAM", "1", 1);
    setenv("USAGE_SAVE", "0", 1);               /* leave the fixture directory alone */
    setenv("COLI_CUDA", "1", 1);
    setenv("COLI_GPUS", "0", 1);
    setenv("QT_NO_WARMSTART", "1", 1);
    /* Deterministic residency: the uploader is a thread, and on a two-vCPU
     * runner it did not run once during the eight tokens (queue of six,
     * 0 uploads, 0 hits, then five FAILs). With QT_UPLOAD_SYNC every
     * promotion is resident before the next group is issued. */
    setenv("QT_UPLOAD_SYNC", "1", 1);
    setenv("COLI_PLACE", "off", 1);
    setenv("HEAT_FILE", "", 1);
    /* the fake backend counts matmuls but computes nothing, so a trunk matrix
     * placed on it would answer garbage; keep the trunk on the CPU here (the
     * placement itself is pinned by test_qwen36_tier_dense) */
    setenv("Q38_TRUNK_GPU", "0", 1);
    /* room for six of the sixteen experts, so promotion has to swap */
    size_t exp_bytes = 3 * dev_alloc_footprint(32 * 8) + 3 * dev_alloc_footprint(1 * sizeof(float));
    char gb[64]; snprintf(gb, sizeof gb, "%.15f", (double)(6 * exp_bytes + exp_bytes / 2) / 1073741824.0);
    setenv("CUDA_EXPERT_GB", gb, 1);
    fake_ndev = 1; fake_uploads = 0; fake_lut_published = 0;

    /* cap 1 < top-2: every expert is reloaded into the single RAM slot each
     * time -- the slot is recycled right after the tier looked at it */
    char *argv[] = { (char *)"qwen38", (char *)"1", (char *)"8", (char *)"./qwen38_tiny_fp8/ref.json" };
    int rc = qwen38_main_unused(4, argv);
    tk(rc == 0, "engine on the fake tier reproduces the oracle tokens and logits (cap 1)");
    qt_fill_wait();   /* the last token's promotions, before the counters are read */

    tk(G.on, "tier started from q38_tier_start on the FP8 fixture");
    tk(G.wfmt == 8, "streaming mode, weight format 8");
    tk(G.exp_bytes == exp_bytes, "exp_bytes charged at cudaMalloc granularity (three matrices, three scale tables)");
    tk(fake_lut_published, "e4m3 LUT published before the first upload");
    tk(fake_uploads > 0 && fake_uploads % 3 == 0, "uploads come in gate/up/down triples");
    tk(last_fmt == 8 && last_bytes == (size_t)G.D * G.Ih, "fmt 8 uploads carry one byte per element");

    pthread_mutex_lock(&G.mx);
    unsigned long long hits = 0; for (int i = 0; i < G.ndev; i++) hits += G.hits[i];
    unsigned long long miss = G.miss;
    int residents = 0, stale = 0;
    for (int l = 0; l < G.nl; l++) for (int e = 0; e < G.ne; e++) {
        residents += qs(l, e)->resident;
        stale += (qs(l, e)->g4 != NULL || qs(l, e)->gs != NULL);
    }
    size_t used = G.used[0];
    pthread_mutex_unlock(&G.mx);
    tk(hits + miss > 0, "qt_issue was consulted for routed experts");
    tk(hits > 0, "resident experts were routed (hits counted even though the fake backend refuses to issue)");
    tk(residents > 0 && residents <= 6, "residency stays within the six-expert budget");
    tk(used == (size_t)residents * G.exp_bytes, "bytes accounted exactly per resident");
    tk(stale == 0, "no slot keeps a pointer into the engine's recycled RAM slot");

    qt_shutdown();
    tk(!G_fp8_stream && !G.on, "shutdown leaves the mode");

    /* Q38_RAM_EXCL=1: a full RAM layer prefers evicting an expert already
     * resident in VRAM over a non-VRAM expert (matching Vulkan's vkt_ram_first).
     * Pass with cap=3 (3 RAM slots per layer, 6-expert VRAM budget across 4 layers):
     * switch off gives up 0 VRAM-resident slots; switch on gives up >0 and reproduces
     * the oracle; direct q38_victim check pins that a newer VRAM-resident slot is
     * evicted ahead of an older non-VRAM slot while protect is still respected. */
    printf(" Q38_RAM_EXCL=1 on the FP8 fixture (3 RAM slots a layer)\n");
    {
        char *argv3[] = { (char *)"qwen38", (char *)"3", (char *)"8", (char *)"./qwen38_tiny_fp8/ref.json" };
        unsigned long long gave[2] = {0, 0};
        for (int a = 0; a < 2; a++) {
            setenv("Q38_RAM_EXCL", a ? "1" : "0", 1);
            unsigned long long g0 = g_q38_ram_excl_gave;
            rc = qwen38_main_unused(4, argv3);
            qt_fill_wait();
            gave[a] = g_q38_ram_excl_gave - g0;
            tk(rc == 0, a ? "Q38_RAM_EXCL=1 reproduces the oracle (cap 3)" : "Q38_RAM_EXCL=0 reproduces the oracle (cap 3)");
            tk(a ? g_q38_ram_excl == 4 : g_q38_ram_excl == 0, a ? "Q38_RAM_EXCL=1: active for all 4 layers" : "Q38_RAM_EXCL=0 (default): plain LRU");
            if (a == 1) {
                /* Find a layer with both a VRAM-resident expert and a non-resident expert */
                int test_l = -1, e_res = -1, e_non = -1;
                for (int l = 0; l < G.nl && test_l < 0; l++) {
                    int r = -1, nr = -1;
                    for (int e = 0; e < G.ne; e++) {
                        if (qt_is_resident(l, e)) { if (r < 0) r = e; }
                        else { if (nr < 0) nr = e; }
                    }
                    if (r >= 0 && nr >= 0) { test_l = l; e_res = r; e_non = nr; }
                }
                tk(test_l >= 0, "found a layer with both VRAM-resident and non-resident experts");
                if (test_l >= 0) {
                    Slot s[2]; memset(s, 0, sizeof s);
                    s[0].eid = e_non; s[0].used = 1;    /* older, NOT in VRAM */
                    s[1].eid = e_res; s[1].used = 10;   /* newer, resident in VRAM */
                    LCache lc; memset(&lc, 0, sizeof lc);
                    lc.slots = s; lc.n = 2; lc.cap = 2;
                    /* With Q38_RAM_EXCL off, plain LRU picks slot 0 (older non-VRAM) */
                    int saved = g_q38_ram_excl;
                    g_q38_ram_excl = 0;
                    tk(q38_victim(&lc, test_l, NULL) == 0, "Q38_RAM_EXCL=0: plain LRU picks older non-VRAM slot");
                    /* With Q38_RAM_EXCL on, picks slot 1 (newer VRAM-resident), preserving non-VRAM slot 0 */
                    g_q38_ram_excl = saved;
                    unsigned long long gb = g_q38_ram_excl_gave;
                    tk(q38_victim(&lc, test_l, NULL) == 1 && g_q38_ram_excl_gave == gb + 1,
                       "Q38_RAM_EXCL=1: prefers VRAM-resident slot as victim and preserves non-VRAM expert");
                    /* Protected VRAM-resident slot falls back to non-VRAM slot 0 */
                    uint8_t prot[2] = {0, 1};
                    tk(q38_victim(&lc, test_l, prot) == 0, "Q38_RAM_EXCL=1: respects protect mask");
                }
            }
            qt_shutdown();
        }
        unsetenv("Q38_RAM_EXCL");
        printf("  slots given up because VRAM held their expert: %llu (off %llu)\n", gave[1], gave[0]);
        tk(gave[0] == 0 && gave[1] > 0, "Q38_RAM_EXCL=1 gave up VRAM-resident RAM slots, default gave up none");
    }

    /* Second pass: the dense trunk on the fake tier. Every dense matrix of the
     * fixture is offered (Q38_TRUNK_MIN_KB=0), quantized to int8 per row and
     * "uploaded"; the fake backend now computes fmt 1 from the uploaded bytes,
     * so the run must reproduce the oracle within its limits like the CPU int8
     * reference (Q38_TRUNK_CPU_INT8=1) does, and every offered matrix must have
     * been placed and released again at shutdown. */
    printf(" trunk on the fake tier\n");
    setenv("Q38_TRUNK_GPU", "1", 1);
    setenv("Q38_TRUNK_MIN_KB", "0", 1);
    setenv("COLI_PLACE", "auto", 1);             /* the placer decides per offer */
    setenv("CUDA_EXPERT_GB", "0.5", 1);          /* room for the trunk and every expert */
    fake_dense_compute = 1; fake_uploads = 0;
    rc = qwen38_main_unused(4, argv);
    tk(rc == 0, "engine with the int8 trunk on the fake tier stays within the oracle's limits");
    tk(g_trunk_n > 0 && qt_dense_count() == g_trunk_n, "every offered dense matrix was placed and uploaded");
    tk(fake_uploads >= g_trunk_n, "one upload per placed matrix");
    size_t budget_off = G.budget[0], trunk_off = G_trunk_bytes[0];
    qt_shutdown();
    tk(qt_dense_count() == 0, "dense handles released at shutdown");
    trunk_bf16_at_placement(0);
    setenv("Q38_TRUNK_CPU_INT8", "0", 1);
    trunk_bf16_at_placement(1);
    unsetenv("Q38_TRUNK_CPU_INT8");

    /* The same with COLI_CUDA_CHAIN=1: the chain's device memory (q38cc_reserve_bytes) is
     * offered as a component of its own before the FP8 tier sizes its expert budget, as on
     * a GGUF, so the budget is the one above less the chain's bytes. Without the offer the
     * promotions fill what the chain allocates after q38_tier_start. */
    printf(" the CUDA chain's reserve beside the FP8 tier\n");
    setenv("COLI_CUDA_CHAIN", "1", 1);
    G_offer_n = 0;                               /* offers are per load; this process opens another model */
    rc = qwen38_main_unused(4, argv);
    tk(rc == 0, "engine with the chain on the fake tier stays within the oracle's limits");
    size_t chain = 0; int chain_dev = QT_PLACE_CPU;
    for (int o = 0; o < G_offer_n; o++)
        if (!strcmp(G_offer[o].name, "chain")) { chain = G_offer[o].bytes; chain_dev = G_offer[o].dev; }
    tk(chain > 0 && chain_dev == G.dev[0], "the chain's reserve offered and placed on its card");
    tk(G_trunk_bytes[0] == trunk_off + chain, "the trunk's bytes on the card count the chain's reserve");
    tk(G.budget[0] == budget_off - chain, "the expert budget leaves the chain's reserve");
    qt_shutdown();
    setenv("COLI_CUDA_CHAIN", "0", 1);

    char mxi[2048]; FILE *mxf = NULL;
    if (argc > 1) { snprintf(mxi, sizeof mxi, "%s/experts-mxfp4/index.json", argv_in[1]); mxf = fopen(mxi, "rb"); }
    if (mxf) {
        fclose(mxf);
        /* Third pass: the experts-mxfp4/ sidecar on the tier (fmt 7 copy mode). The CPU's run
         * first, then the tier with every group refused (the CPU computes every expert: the
         * same bits), then the fake card computing the residents (twice: the same bits). */
        const char *snap = argv_in[1];
        printf(" mxfp4 experts on the tier (%s)\n", snap);
        char ref[2048], cpu[2048], refused[2048], dev1[2048], dev2[2048];
        snprintf(ref, sizeof ref, "%s/ref.json", snap);
        snprintf(cpu, sizeof cpu, "%s/tier_cpu.f32", snap);
        snprintf(refused, sizeof refused, "%s/tier_refused.f32", snap);
        snprintf(dev1, sizeof dev1, "%s/tier_dev1.f32", snap);
        snprintf(dev2, sizeof dev2, "%s/tier_dev2.f32", snap);
        char *argvm[] = { (char *)"qwen38", (char *)"1", (char *)"8", ref };
        setenv("SNAP", snap, 1);
        setenv("Q38_EXPERT_LOWBIT", "mxfp4", 1);
        setenv("Q38_TRUNK_GPU", "0", 1);         /* the trunk on the CPU: only the experts move */
        setenv("COLI_PLACE", "off", 1);
        G_offer_n = 0;                           /* the passes above left their offers */
        fake_dense_compute = 0;
        /* the fixture's expert: gate/up [8, 32] and down [32, 8], 128 nibble bytes each, and
         * 8 + 8 + 32 scale bytes; room for six of the sixteen, so promotion has to swap */
        size_t mx_bytes = 3 * dev_alloc_footprint(32 * 8 / 2) + 2 * dev_alloc_footprint(8) + dev_alloc_footprint(32);
        snprintf(gb, sizeof gb, "%.15f", (double)(6 * mx_bytes + mx_bytes / 2) / 1073741824.0);
        setenv("CUDA_EXPERT_GB", gb, 1);

        setenv("COLI_CUDA", "0", 1); setenv("DUMP", cpu, 1);
        rc = qwen38_main_unused(4, argvm);
        tk(rc == 0, "the CPU on the mxfp4 sidecar reproduces the oracle (cap 1)");

        setenv("COLI_CUDA", "1", 1); setenv("DUMP", refused, 1);
        fake_uploads = 0;
        rc = qwen38_main_unused(4, argvm);
        qt_fill_wait();
        tk(rc == 0, "the engine on the mxfp4 tier reproduces the oracle tokens and logits");
        tk(G.on && G.wfmt == 7 && G_mx4_stream && qt_streaming(), "tier started from q38_tier_start in its fmt 7 copy mode");
        tk(G.exp_bytes == mx_bytes, "exp_bytes: three nibble matrices and three scale BYTE tables");
        tk(fake_uploads > 0 && fake_uploads % 3 == 0 && last_fmt == 7 && last_bytes == (size_t)G.D * G.Ih / 2,
           "fmt 7 uploads in triples, half a byte per weight");
        pthread_mutex_lock(&G.mx);
        unsigned long long mhits = 0; for (int i = 0; i < G.ndev; i++) mhits += G.hits[i];
        int mres = 0, mstale = 0;
        for (int l = 0; l < G.nl; l++) for (int e = 0; e < G.ne; e++) {
            mres += qs(l, e)->resident;
            mstale += (qs(l, e)->g4 != NULL || qs(l, e)->gs != NULL);
        }
        size_t mused = G.used[0];
        pthread_mutex_unlock(&G.mx);
        tk(mhits > 0 && mres > 0 && mres <= 6 && mused == (size_t)mres * G.exp_bytes,
           "residents routed (hits), within the six-expert budget, bytes accounted per resident");
        tk(mstale == 0, "no slot keeps a pointer into the engine's records");
        int same = 0; double rel = dump_rel(refused, cpu, &same);
        tk(rel >= 0 && same, "every group refused: the last logits are the CPU run's to the bit");
        qt_shutdown();
        tk(!G_mx4_stream && !G.on, "shutdown leaves the mode");

        fake_own_mx4 = 1; fake_group_hook = mx_compute; mx_groups = 0;
        setenv("DUMP", dev1, 1);
        rc = qwen38_main_unused(4, argvm);
        tk(rc == 0, "the fake card computing the residents: the oracle tokens and logits");
        int computed = mx_groups;
        qt_shutdown();
        setenv("DUMP", dev2, 1);
        rc = qwen38_main_unused(4, argvm);
        tk(rc == 0, "and again");
        qt_shutdown();
        /* the chain beside it: its MoE kernels have no fmt 7, so the routed experts take the
         * host's step and the tier's groups compute the residents (the trunk on the fake card) */
        setenv("COLI_CUDA_CHAIN", "1", 1); setenv("Q38_TRUNK_GPU", "1", 1); setenv("Q38_TRUNK_MIN_KB", "0", 1);
        setenv("COLI_PLACE", "auto", 1); setenv("CUDA_EXPERT_GB", "0.5", 1); unsetenv("DUMP");
        G_offer_n = 0; fake_dense_compute = 1; mx_groups = 0;
        rc = qwen38_main_unused(4, argvm);
        tk(rc == 0, "with COLI_CUDA_CHAIN=1 and the trunk on the fake card: within the oracle's limits");
        int fmt7 = -1, gs7 = -1;
        tk(G.on && G.wfmt == 7 && qt_chain_format(&fmt7, &gs7) && fmt7 == 7 && gs7 == 32,
           "the chain reports fmt 7 (MXFP4, gs=32) for resident routed experts");
        qt_shutdown();
        setenv("COLI_CUDA_CHAIN", "0", 1); setenv("Q38_TRUNK_GPU", "0", 1); setenv("COLI_PLACE", "off", 1);
        fake_dense_compute = 0;
        fake_own_mx4 = 0; fake_group_hook = NULL; fake_group_out = NULL;
        tk(computed > 0, "the card computed resident experts");
        rel = dump_rel(dev1, cpu, &same);
        printf("  last logits, card vs CPU: max |d| / max |CPU| = %.3g%s\n", rel, same ? " (identical)" : "");
        tk(rel >= 0 && rel <= 1e-6, "within 1e-6 of the CPU's (the device's rows join the sum after the CPU's)");
        dump_rel(dev2, dev1, &same);
        tk(same, "two runs with the same residency give the same bits");
        unsetenv("Q38_EXPERT_LOWBIT"); unsetenv("DUMP");
    } else if (argc > 1) {
        /* Third pass: the int4-g64 sidecar. By default (Q38_INT4_TIER unset) the
         * tier stays off -- opt-in only -- and the CPU reproduces ref_int4.json.
         * With Q38_INT4_TIER=1: unaligned geometries (hidden/inter not multiples
         * of 64) are declined; aligned geometries start in fmt 4 gs 64 copy mode
         * (qt_source_planar(1)), upload planar-to-pairs triples, route residents,
         * match the CPU run bit-for-bit when groups are refused, and refuse
         * pointer mode (cap >= experts). */
        const char *snap = argv_in[1];
        Cfg cfg; q38_load_cfg(&cfg, snap);
        printf(" int4-g64 experts (%s, hidden=%d inter=%d experts=%d)\n", snap, cfg.hidden, cfg.inter, cfg.experts);
        char ref[2048]; snprintf(ref, sizeof ref, "%s/ref_int4.json", snap);
        char *argv4[] = { (char *)"qwen38", (char *)"2", (char *)"8", ref };
        setenv("SNAP", snap, 1);
        setenv("Q38_EXPERT_INT4", "1", 1);
        setenv("Q38_TRUNK_GPU", "0", 1);
        setenv("COLI_PLACE", "off", 1);
        unsetenv("Q38_TRUNK_MIN_KB");
        unsetenv("Q38_INT4_TIER");
        fake_uploads = 0; fake_dense_compute = 0;
        unsigned long long before = G.miss; for (int i = 0; i < QT_MAX_DEV; i++) before += G.hits[i];
        rc = qwen38_main_unused(4, argv4);
        tk(rc == 0, "engine with int4 experts under COLI_CUDA=1 (Q38_INT4_TIER unset) reproduces the int4 reference");
        tk(!G.on && !G_fp8_stream, "the tier declined by default (Q38_INT4_TIER is opt-in)");
        tk(fake_uploads == 0 && qt_dense_count() == 0, "nothing was uploaded, experts or trunk");
        unsigned long long consulted = G.miss; for (int i = 0; i < QT_MAX_DEV; i++) consulted += G.hits[i];
        tk(consulted == before, "qt_issue never took a routed expert off the CPU");

        setenv("Q38_INT4_TIER", "1", 1);
        if (cfg.hidden % 64 || cfg.inter % 64) {
            fake_uploads = 0;
            rc = qwen38_main_unused(4, argv4);
            tk(rc == 0, "Q38_INT4_TIER=1 on unaligned geometry reproduces the int4 reference on CPU");
            tk(!G.on && fake_uploads == 0, "Q38_INT4_TIER=1 declines hidden/inter not multiples of 64");
        } else {
            char cpu[2048], refused[2048], cap_full[32];
            snprintf(cpu, sizeof cpu, "%s/tier_int4_cpu.f32", snap);
            snprintf(refused, sizeof refused, "%s/tier_int4_refused.f32", snap);
            snprintf(cap_full, sizeof cap_full, "%d", cfg.experts);
            char *argv4_c1[] = { (char *)"qwen38", (char *)"1", (char *)"8", ref };
            char *argv4_full[] = { (char *)"qwen38", cap_full, (char *)"8", ref };
            size_t int4_bytes = 3 * dev_alloc_footprint((size_t)cfg.hidden * cfg.inter / 2)
                              + 2 * dev_alloc_footprint((size_t)cfg.inter * (cfg.hidden / 64) * sizeof(float))
                              + dev_alloc_footprint((size_t)cfg.hidden * (cfg.inter / 64) * sizeof(float));
            snprintf(gb, sizeof gb, "%.15f", (double)(6 * int4_bytes + int4_bytes / 2) / 1073741824.0);
            setenv("CUDA_EXPERT_GB", gb, 1);
            G_offer_n = 0;

            setenv("COLI_CUDA", "0", 1); setenv("DUMP", cpu, 1);
            rc = qwen38_main_unused(4, argv4_c1);
            tk(rc == 0, "the CPU on the int4-g64 sidecar reproduces the int4 reference (cap 1)");

            setenv("COLI_CUDA", "1", 1); setenv("DUMP", refused, 1);
            fake_uploads = 0;
            rc = qwen38_main_unused(4, argv4_c1);
            qt_fill_wait();
            tk(rc == 0, "Q38_INT4_TIER=1 on the fake tier reproduces the int4 reference");
            tk(G.on && G.wfmt == 4 && G.egs == 64 && qt_streaming() && G_src_planar,
               "tier started from q38_tier_start in fmt 4 gs 64 copy mode with planar source");
            tk(G.exp_bytes == int4_bytes, "exp_bytes: three int4 nibble matrices and three f32 group-scale tables");
            tk(fake_uploads > 0 && fake_uploads % 3 == 0 && last_fmt == 4 && last_bytes == (size_t)G.D * G.Ih / 2,
               "fmt 4 uploads in triples, half a byte per weight");
            pthread_mutex_lock(&G.mx);
            unsigned long long ihits = 0; for (int i = 0; i < G.ndev; i++) ihits += G.hits[i];
            int ires = 0, istale = 0;
            for (int l = 0; l < G.nl; l++) for (int e = 0; e < G.ne; e++) {
                ires += qs(l, e)->resident;
                istale += (qs(l, e)->g4 != NULL || qs(l, e)->gs != NULL);
            }
            size_t iused = G.used[0];
            pthread_mutex_unlock(&G.mx);
            tk(ihits > 0 && ires > 0 && ires <= 6 && iused == (size_t)ires * G.exp_bytes,
               "int4 residents routed (hits), within the six-expert budget, bytes accounted per resident");
            tk(istale == 0, "no int4 slot keeps a pointer into the engine's recycled RAM slab");
            int same = 0; double rel = dump_rel(refused, cpu, &same);
            tk(rel >= 0 && same, "every int4 group refused: the last logits are the CPU run's to the bit");
            qt_shutdown();
            tk(!G.on && !G_src_planar, "shutdown leaves int4 tier mode and clears planar flag");

            /* Pointer mode (cap >= experts) must be refused because LRU slabs are recycled */
            unsetenv("DUMP");
            fake_uploads = 0;
            rc = qwen38_main_unused(4, argv4_full);
            tk(rc == 0, "Q38_INT4_TIER=1 with cap >= experts falls back to CPU and reproduces the reference");
            tk(!G.on && fake_uploads == 0, "Q38_INT4_TIER=1 refuses pointer mode (cap >= experts)");
        }
        unsetenv("Q38_INT4_TIER");
        unsetenv("Q38_EXPERT_INT4");
        unsetenv("DUMP");
    }

    if (t_fails) { printf("test_qwen38_tier_engine: %d failure(s)\n", t_fails); return 1; }
    printf("test_qwen38_tier_engine: ok\n");
    return 0;
}
