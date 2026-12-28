/* A step of qwen36's int4 experts taken by expert (moe_xf_jobs), on a small container written here.
 * It dates the slots it gives back by how many rows asked for their experts, the most used last, so
 * the next load evicts the one the step needed least. A prompt whose outputs the free RAM has no
 * room for goes in blocks of rows, with the bits of one block and of a row at a time. The threads
 * read each expert the cache lacks once, some at the same time, into buffers this thread allocated,
 * and an expert stays in its slot while it computes, whatever PILOT loads meanwhile. Pinned slots are
 * nobody else's. Two more processes take the same steps, one with PAR_LOAD=0 and one with PF_CHUNK=1:
 * one read at a time.
 * test_qwen36_prompt_jobs.py has a whole engine's logits. */
#define _GNU_SOURCE
#include <stdio.h>
#include "../compat.h"
#ifndef _WIN32
#include <sys/wait.h>
#endif
static double free_gb = 64;
#define compat_mem_available_gb() free_gb
static void *noted_malloc(size_t n);
#define malloc(n) noted_malloc(n)
static ssize_t slow_pread(int fd, void *buf, size_t n, off_t off);
#undef pread
#define pread(fd, buf, n, off) slow_pread(fd, buf, n, off)
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#undef malloc
#undef pread

enum { D = 64, I = 128, E = 8, K = 2, S = 7, ROWS = 600, L = 1, NOTES = 4096 };   /* L: the steps' layer, the second of two */
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static unsigned seed = 7;
static unsigned rnd(void) { seed = seed * 1103515245u + 12345u; return seed >> 8; }
static float real(void) { return (float)(rnd() % 2001) / 1000.f - 1.f; }

/* the engine's last allocations, and whether main's thread made each */
static struct { void *p; int here; } note[NOTES];
static unsigned notes;
static pthread_t here;
static void *noted_malloc(size_t n) {
    void *p = malloc(n);
    const unsigned i = __atomic_fetch_add(&notes, 1, __ATOMIC_RELAXED) % NOTES;
    note[i].p = p; note[i].here = pthread_equal(pthread_self(), here);
    return p;
}
static int allocated_here(const void *p) {
    for (int i = 0; i < NOTES; i++) if (note[i].p == p && note[i].here) return 1;
    return 0;
}

/* the engine's reads: as slow as a disk's, and how many ran at the same time */
static int read_us, reading, most_reading;
/* by the engine's clock: MinGW's usleep() is Sleep(us / 1000), no pause at all below a millisecond */
static void slow_for(int us) { for (const double until = now_s() + 1e-6 * us; now_s() < until; ) usleep((unsigned)us); }
static int meet;   /* the reads wait for each other until so many have been under way at once; for 20 s, and once, if they never are */
static void meet_others(void) {
    for (const double until = now_s() + 20; __atomic_load_n(&most_reading, __ATOMIC_RELAXED) < __atomic_load_n(&meet, __ATOMIC_RELAXED); usleep(50))
        if (now_s() > until) __atomic_store_n(&meet, 0, __ATOMIC_RELAXED);
}
static Model *loaded;   /* of the model named here a load of PILOT's, 1000 s long, ends during the next read */
static _Thread_local int quick;
static ssize_t slow_pread(int fd, void *buf, size_t n, off_t off) {
    const int now = __atomic_add_fetch(&reading, 1, __ATOMIC_RELAXED);
    int most = __atomic_load_n(&most_reading, __ATOMIC_RELAXED);
    while (now > most && !__atomic_compare_exchange_n(&most_reading, &most, now, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    if (read_us && !quick) { slow_for(read_us); meet_others(); }
    Model *m = __atomic_exchange_n(&loaded, NULL, __ATOMIC_ACQ_REL);
    if (m) { pthread_mutex_lock(&g_pilot_mx); m->t_disk += 1000; pthread_mutex_unlock(&g_pilot_mx); }
#ifdef _WIN32
    const ssize_t got = compat_pread(fd, buf, n, off);
#else
    const ssize_t got = pread(fd, buf, n, off);
#endif
    __atomic_sub_fetch(&reading, 1, __ATOMIC_RELAXED);
    return got;
}

/* PILOT's worker, loading an expert after the other into the slots nobody holds */
static int pilot_over;
static void *busy_pilot(void *model) {
    Model *m = model;
    quick = 1;
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    for (unsigned r = 1; !__atomic_load_n(&pilot_over, __ATOMIC_ACQUIRE); r = r * 1103515245u + 12345u) {
        const int e = (int)((r >> 16) % E);
        pthread_mutex_lock(&g_pilot_mx); m->is_queued[L * E + e] = 1; pthread_mutex_unlock(&g_pilot_mx);
        pilot_realload(m, L, e);
        usleep(100);
    }
    return NULL;
}

/* E experts of random codes, with a random scale per 64 weights */
static void container(const char *path) {
    const size_t weights = 3 * D * I / 2, scales = 3 * D * I / 64;
    char head[4096]; size_t n = 0;
    for (int e = 0; e < E; e++) {
        const size_t at = (size_t)e * (weights + 4 * scales);
        n += (size_t)snprintf(head + n, sizeof head - n,
            "%s\"model.layers.1.mlp.experts.%d.merged_weight\":{\"dtype\":\"U8\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]},"
            "\"model.layers.1.mlp.experts.%d.qs\":{\"dtype\":\"F32\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]}",
            e ? "," : "{", e, weights, at, at + weights, e, scales, at + weights, at + weights + 4 * scales);
        CHECK(n + 1 < sizeof head);
    }
    head[n++] = '}';
    const uint64_t length = n;
    FILE *f = fopen(path, "wb");
    CHECK(f && fwrite(&length, 8, 1, f) == 1 && fwrite(head, 1, n, f) == n);
    for (int e = 0; e < E; e++) {
        for (size_t i = 0; i < weights; i++) CHECK(fputc((int)(rnd() & 255), f) != EOF);
        for (size_t i = 0; i < scales; i++) { const float s = 0.01f + 0.01f * real(); CHECK(fwrite(&s, sizeof s, 1, f) == 1); }
    }
    CHECK(fclose(f) == 0);
}

static void empty_cache(LCache *lc, int cap) {
    memset(lc, 0, sizeof *lc);
    lc->cap = cap; lc->slots = calloc((size_t)cap, sizeof(Slot)); lc->slot_by_expert = malloc(E * sizeof(int));
    for (int e = 0; e < E; e++) lc->slot_by_expert[e] = -1;
}

int main(void) {
    static Model M;
    static float x[ROWS * D], out[ROWS * D], one[2][ROWS * D], val[ROWS * K];
    static int idx[2][ROWS * K], active[2] = { 0, L };
    static uint8_t pinned[2 * E], queued[2 * E];
    static LCache layers[2], *lc = &layers[L];
    int lacked[K + 1] = { 0 }, serial = 0;
#ifndef _WIN32
    for (int i = 0; i < 2 && !serial; i++) {                      /* one after the other: their teams spin */
        const pid_t child = fork();
        CHECK(child >= 0);
        int status;
        if (!child) { serial = 1; setenv(i ? "PF_CHUNK" : "PAR_LOAD", i ? "1" : "0", 1); }
        else CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
#endif
    here = pthread_self();
    for (int i = 0; i < ROWS * D; i++) x[i] = real();
    for (int i = 0; i < ROWS * K; i++) val[i] = real();

    const char *tmp = getenv("TMPDIR");
    char dir[1024], path[1100];
    snprintf(dir, sizeof dir, "%s/qwen36-jobs-XXXXXX", tmp && *tmp ? tmp : ".");
    CHECK(mkdtemp(dir));
    snprintf(path, sizeof path, "%s/experts.safetensors", dir);
    container(path);
    st_init(&M.S, dir);

    Cfg *c = &M.c; c->n_layers = 2; c->n_experts = E; c->topk = K; c->inter = I; c->hidden = D; c->expert_gs = 64;
    M.active_of = active; M.is_pinned = pinned;
    empty_cache(&layers[0], 1); empty_cache(lc, E); M.cache = layers;
    for (int e = 0; e < E; e++) { Slot *s; expert_get(&M, L, e, &s); CHECK(s == &lc->slots[e] && s->pw); s->used = (uint64_t)(50 + e); }

    /* rows an expert: 5 has five, 1 four, 3 and 6 two (6 the later ones), 0 one; 2, 4 and 7 none */
    static const int few[S * K] = { 5, 1,  5, 1,  5, 1,  5, 1,  5, 3,  3, 6,  6, 0 }, order[] = { 0, 3, 6, 1, 5 };
    M.clock = 100; M.hits = M.miss = 0;
    moe_xf_jobs(&M, L, x, S, out, few, val);
    for (int j = 0; j < 5; j++) CHECK(lc->slots[order[j]].used == (uint64_t)(101 + j));   /* the step's own dates, not the time each was taken */
    CHECK(M.clock >= 105);                                        /* a later step's are newer */
    CHECK(lc->slots[2].used == 52 && lc->slots[4].used == 54 && lc->slots[7].used == 57);
    CHECK(M.hits == S * K && M.miss == 0);                        /* a hit a pair, as a row at a time */

    for (int s = 0; s < ROWS; s++) {                              /* any two experts; and one that has more rows than a job takes */
        idx[0][s * K] = (int)(rnd() % E); idx[0][s * K + 1] = (idx[0][s * K] + 1 + (int)(rnd() % (E - 1))) % E;
        idx[1][s * K] = 3; idx[1][s * K + 1] = (4 + (int)(rnd() % (E - 1))) % E;
    }
    for (int t = 0; t < 2; t++) {
        uint64_t clock = M.clock;
        for (int s = 0; s < ROWS; s++) moe_xf_run(&M, L, x + s * D, 1, one[t] + s * D, idx[t] + s * K, val + s * K);
        CHECK(M.clock - clock == ROWS * 2 * K);                   /* nothing missing: in token order, a pair dated twice */
        clock = M.clock; memset(out, 0, sizeof out); free_gb = 64;
        moe_xf_run(&M, L, x, ROWS, out, idx[t], val);             /* however many the rows */
        CHECK(!memcmp(out, one[t], sizeof out));
        CHECK(M.clock - clock == ROWS * 2 * K);
        int nonzero = 0; for (int i = 0; i < ROWS * D; i++) nonzero += one[t][i] != 0.f;
        CHECK(nonzero > ROWS * D / 2);
        for (int blocks = 1; blocks <= 3; blocks++) {             /* RAM for all the rows' outputs; for 350 rows'; for none: 256 rows a block */
            free_gb = blocks == 1 ? 64 : blocks == 2 ? 8 * 350.5 * K * D * sizeof(float) / 1e9 : 0;
            memset(out, 0, sizeof out);
            const uint64_t hits = M.hits; clock = M.clock;
            moe_xf_jobs(&M, L, x, ROWS, out, idx[t], val);
            CHECK(!memcmp(out, one[t], sizeof out));
            CHECK(M.hits - hits == ROWS * K);
            CHECK(M.clock - clock == (uint64_t)(blocks * 2 * E)); /* a block reserves E dates, and takes each expert once */
        }
    }
    for (int e = 0; e < E; e++) CHECK(!slot_busy(&lc->slots[e]));

    static const int caps[3] = { E, 3, 3 };                       /* an empty cache: room for every expert, for three, for three with PILOT in it */
    free_gb = 64; read_us = 500; M.is_queued = queued; meet = !serial && expert_jobs_team() > 1 ? 2 : 0;
    for (int t = 0; t < 3; t++) {
        empty_cache(lc, caps[t]);
        pthread_t pilot;
        if (t == 2) CHECK(pthread_create(&pilot, NULL, busy_pilot, &M) == 0);
        for (int step = 0; step < 40; step++) {
            pthread_mutex_lock(&g_pilot_mx); double disk = M.t_disk; pthread_mutex_unlock(&g_pilot_mx);
            const double start = tm_now();
            memset(out, 0, sizeof out); M.miss = 0;
            if (t < 2) { memset(queued, 1, sizeof queued); loaded = step & 2 ? &M : NULL; }
            moe_xf_run(&M, L, x, ROWS, out, idx[step & 1], val);
            CHECK(!memcmp(out, one[step & 1], sizeof out));
            if (t == 2) continue;                                 /* what is missing now depends on PILOT */
            CHECK(M.miss == (uint64_t)(step ? E - caps[t] : E));  /* each expert the cache lacked, once */
            CHECK(!M.miss || (!memchr(queued + L * E, 1, E) && !memchr(queued, 0, E)));   /* and PILOT will not read them again: the layer's, no other's */
            if (step & 2 && M.miss) disk += 1000;                 /* PILOT's time stays */
            CHECK(M.t_disk - disk <= (tm_now() - start) / 1e3);   /* reads that overlap are not added up */
            /* the threads that read do not compute meanwhile: their time is there, over the team */
            CHECK(M.t_disk - disk >= .99e-6 * read_us * (double)M.miss / expert_jobs_team());
        }
        if (t == 1) CHECK(!serial && expert_jobs_team() > 1 ? most_reading > 1 : most_reading == 1);
        if (t == 1) for (int s = 0; s < 60; s++) {                /* a row at a time lacks none of its experts, one or both */
            memset(out, 0, D * sizeof(float)); M.hits = M.miss = 0; const uint64_t clock = M.clock; const double disk = M.t_disk;
            const int lack = !slot_indexed(&M, L, idx[0][s * K]) + !slot_indexed(&M, L, idx[0][s * K + 1]);
            moe_xf_run(&M, L, x + s * D, 1, out, idx[0] + s * K, val + s * K);
            CHECK(!memcmp(out, one[0] + s * D, D * sizeof(float)) && M.hits + M.miss == K);
            CHECK(M.miss == (uint64_t)lack);                      /* its read evicts none of its own */
            CHECK(M.clock - clock == (uint64_t)((lack > 1 ? E : 0) + 2 * K));   /* by expert from two on */
            CHECK(lack ? M.t_disk - disk >= .99e-6 * read_us : M.t_disk == disk);   /* a read is in the disk's time either way */
            lacked[lack]++;
        }
        if (t == 1) for (int s = 0; s + 21 <= ROWS; s += 21) {    /* the first of 21 rows lacks nothing, the others do: each once */
            moe_xf_run(&M, L, x + s * D, 1, out, idx[0] + s * K, val + s * K);
            int asked[E] = { 0 }, lack = 0;
            for (int i = s * K; i < (s + 21) * K; i++) asked[idx[0][i]] = 1;
            for (int e = 0; e < E; e++) lack += asked[e] && !slot_indexed(&M, L, e);
            memset(out, 0, 21 * D * sizeof(float)); M.miss = 0;
            moe_xf_run(&M, L, x + s * D, 21, out, idx[0] + s * K, val + s * K);
            CHECK(!memcmp(out, one[0] + s * D, 21 * D * sizeof(float)) && lack > 1 && M.miss == (uint64_t)lack);
        }
        if (t == 2) { __atomic_store_n(&pilot_over, 1, __ATOMIC_RELEASE); pthread_join(pilot, NULL); }
        CHECK(lc->n == caps[t]);
        for (int i = 0; i < lc->n; i++) CHECK(!slot_busy(&lc->slots[i]) && (t == 2 || allocated_here(lc->slots[i].pw)));
    }
    CHECK(lacked[0] && lacked[1] && lacked[2]);

    empty_cache(lc, 4); meet = 0;                                 /* four slots, two of them pinned: the reads take the others, both */
    for (int e = 0; e < 2; e++) { pinned[L * E + e] = 1; Slot *s; expert_get(&M, L, e, &s); CHECK(s->pinned); }
    most_reading = 0; meet = !serial && expert_jobs_team() > 1 ? 2 : 0;
    for (int step = 0; step < 20; step++) {
        memset(out, 0, sizeof out);
        moe_xf_run(&M, L, x, ROWS, out, idx[step & 1], val);
        CHECK(!memcmp(out, one[step & 1], sizeof out));
        for (int e = 0; e < 2; e++) CHECK(slot_indexed(&M, L, e) == &lc->slots[e] && lc->slots[e].pinned);
    }
    CHECK(most_reading == (!serial && expert_jobs_team() > 1 ? 2 : 1));
    memset(pinned, 0, sizeof pinned);
    for (int e = 2; e < 4; e++) lc->slots[e].pinned = 1;          /* all four: the oldest gives its slot, and the step ends */
    memset(out, 0, sizeof out);
    moe_xf_run(&M, L, x, ROWS, out, idx[0], val);
    CHECK(!memcmp(out, one[0], sizeof out));

    /* an expert pinned and not read yet, which one row asks for: it is read first, and no later read takes its slot */
    static const int others[7] = { 0, 1, 2, 3, 4, 6, 7 };
    static int late[ROWS * K];
    for (int i = 0; i < ROWS; i++) { late[i * K] = others[i % 7]; late[i * K + 1] = others[(i + 1) % 7]; }
    late[1] = 5;
    pinned[L * E + 5] = 1;
    for (int step = 0; step < 20; step++) {
        empty_cache(lc, 3);
        moe_xf_run(&M, L, x, ROWS, out, late, val);
        CHECK(slot_indexed(&M, L, 5) && slot_indexed(&M, L, 5)->pinned);
    }
    pinned[L * E + 5] = 0;

    static const int four[4] = { 0, 1, 2, 3 };                    /* a row of four in a cache of three that lacks the first: */
    c->topk = 4; empty_cache(lc, 3);                              /* its read evicts the last, and the last one's the first */
    for (int e = 1; e < 4; e++) { Slot *s; expert_get(&M, L, e, &s); }
    M.miss = 0;
    moe_xf_run(&M, L, x, 1, out, four, val);
    CHECK(M.miss == 2);
    for (int i = 0; i < M.S.nfd; i++) { close(M.S.fds[i]); if (M.S.dfds[i] >= 0) close(M.S.dfds[i]); }   /* Windows keeps an open file */
    CHECK(remove(path) == 0);
#ifdef _WIN32
    CHECK(_rmdir(dir) == 0);
#else
    CHECK(rmdir(dir) == 0);
#endif
    if (serial) return 0;
    printf("ok: %d rows in one block, two and three, from a full cache and from empty ones, with PILOT, pinned slots, PAR_LOAD=0 and PF_CHUNK=1\n", ROWS);
    return 0;
}
