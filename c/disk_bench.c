/* disk_bench.c — per-drive mirror measurement helper (issue #3640, MS2).
 *
 * Standalone tool consumed by `coli tune --budget-hours` (autotune.py):
 * discovers the mirror layout from the environment (COLI_MODEL_MIRROR /
 * COLI_MODEL_DIRS / COLI_DISK_WEIGHTS — the same semantics the engines use,
 * see coli_env.h and docs/ENVIRONMENT.md "Dual-SSD streaming"), measures
 * per-drive sequential and random read throughput with O_DIRECT where the
 * platform offers it, and prints ONE JSON report (schema_version 1) on
 * stdout. Mirrors are READ-ONLY here: nothing is ever written, matching the
 * engine rule that .coli_usage/.coli_kv stay on the primary.
 *
 * Degrade, never crash: a missing or unreadable directory is reported with
 * readable=false + an error string and the run continues; a single drive
 * yields the baseline (mirrored=false, no weights proposed). All throughput
 * math guards total_bytes==0 and elapsed==0 (null, never NaN). Path inputs
 * are bounded and traversal components (".." as a whole component) are
 * rejected, so a hostile env value cannot escape the configured directories.
 *
 * NOT part of `make check`: build on demand with `make disk_bench`.
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE 1
#endif

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#if defined(_WIN32)
#include <malloc.h> /* _aligned_malloc / _aligned_free */
#endif

#define DB_MAX_DIRS    16
#define DB_MAX_PATH    4096
#define DB_MAX_ERR     192
#define DB_BLOCK       (1u << 20)   /* 1 MiB probe block */
#define DB_SEQ_CAP     (512u << 20) /* stop the sequential sweep at 512 MiB */
#define DB_RAND_READS  64
#define DB_BATCH_SLOTS 240          /* mirror_policy.h round-robin period */
#define DB_GB          1000000000.0

typedef struct {
    char     path[DB_MAX_PATH];
    int      mirror;      /* 0 = primary, 1 = mirror copy */
    int      readable;
    char     err[DB_MAX_ERR];
    char     file[DB_MAX_PATH];
    off_t    fsize;
    int      fd;          /* kept open for the engine-mode replay, -1 when closed */
    double   seq_gbps;
    double   rand_gbps;
} Drive;

/* ------------------------------------------------------------------ time */

static double now_sec(void)
{
    struct timespec ts;
#if defined(CLOCK_MONOTONIC)
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
#endif
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

/* ------------------------------------------------------------------- rng */

static uint64_t rng_state = 0x243F6A8885A308D3ull;

static uint64_t rng_next(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

/* ------------------------------------------------------------- utilities */

static char *db_strdup(const char *s)
{
    size_t n = strlen(s) + 1;
    char  *p = (char *)malloc(n);
    if (p)
        memcpy(p, s, n);
    return p;
}

/* Bounded, injection-safe path check: non-empty, under DB_MAX_PATH, no
 * control characters, and no ".." as a whole path component (a substring
 * like "a..b" is fine). */
static int path_sane(const char *s)
{
    const char *p;
    size_t      n;
    if (!s)
        return 0;
    n = strlen(s);
    if (n == 0 || n >= DB_MAX_PATH)
        return 0;
    for (p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c < 0x20 || c == 0x7f)
            return 0;
    }
    for (p = s; *p;) {
        const char *q = strstr(p, "..");
        if (!q)
            break;
        if ((q == s || q[-1] == '/' || q[-1] == '\\') &&
            (q[2] == '\0' || q[2] == '/' || q[2] == '\\'))
            return 0;
        p = q + 2;
    }
    return 1;
}

/* Split a ';'/',' separated value in place into tokens. Returns the count. */
static int split_list(char *s, char **out, int max)
{
    int   n = 0;
    char *p = s;
    while (n < max) {
        char *start, *end;
        while (*p == ' ' || *p == '\t' || *p == ';' || *p == ',')
            p++;
        if (!*p)
            break;
        start = p;
        while (*p && *p != ';' && *p != ',')
            p++;
        end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t'))
            end--;
        if (end > start) {
            *end = '\0';
            out[n++] = start;
        }
        if (*p)
            p++; /* step over the separator */
    }
    return n;
}

/* pread where the platform has it; lseek+read elsewhere (MinGW). */
static long long read_at(int fd, void *buf, size_t n, off_t off)
{
#if defined(_WIN32)
    if (_lseeki64(fd, off, SEEK_SET) < 0)
        return -1;
    return (long long)read(fd, buf, n);
#else
    return (long long)pread(fd, buf, n, off);
#endif
}

static void *db_alloc(size_t n)
{
#if defined(_WIN32)
    return _aligned_malloc(n, 4096);
#else
    void *p = NULL;
    if (posix_memalign(&p, 4096, n) != 0)
        return NULL;
    return p;
#endif
}

static void db_free(void *p)
{
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

/* ------------------------------------------------------- probe file scan */

/* Largest regular file directly inside dir; 0 when none is >= DB_BLOCK
 * (small/zero-byte shards yield null metrics, never a divide by zero). */
static int scan_dir_for_file(const char *dir, char *out, size_t outsz, off_t *osize)
{
    DIR          *d = opendir(dir);
    struct dirent *e;
    int           found = 0;
    off_t         best  = 0;
    if (!d)
        return 0;
    while ((e = readdir(d)) != NULL) {
        char          path[DB_MAX_PATH];
        struct stat   st;
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0)
            continue;
        if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >= (int)sizeof path)
            continue;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode))
            continue;
        if (st.st_size > best) {
            best = st.st_size;
            snprintf(out, outsz, "%s", path);
            found = 1;
        }
    }
    closedir(d);
    if (found && best >= (off_t)DB_BLOCK) {
        *osize = best;
        return 1;
    }
    return 0;
}

/* qwen38 sidecar layout: shards live under <dir>/experts-* subdirs. */
static int scan_experts_for_file(const char *dir, char *out, size_t outsz, off_t *osize)
{
    DIR            *d = opendir(dir);
    struct dirent  *e;
    int             found = 0;
    if (!d)
        return 0;
    while ((e = readdir(d)) != NULL) {
        char sub[DB_MAX_PATH];
        if (strncmp(e->d_name, "experts-", 8) != 0)
            continue;
        if (snprintf(sub, sizeof sub, "%s/%s", dir, e->d_name) >= (int)sizeof sub)
            continue;
        if (scan_dir_for_file(sub, out, outsz, osize)) {
            found = 1;
            break;
        }
    }
    closedir(d);
    return found;
}

static int find_probe_file(const char *dir, char *out, size_t outsz, off_t *osize)
{
    if (scan_dir_for_file(dir, out, outsz, osize))
        return 1;
    return scan_experts_for_file(dir, out, outsz, osize);
}

/* ------------------------------------------------------------- raw reads */

static int open_probe(const char *path)
{
    int fd;
#ifdef O_DIRECT
    fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0)
        return fd;
    if (errno != EINVAL)
        return -1;
    /* fall through: filesystem without O_DIRECT support */
#endif
    fd = open(path, O_RDONLY);
    if (fd < 0)
        return -1;
#if defined(F_NOCACHE)
    (void)fcntl(fd, F_NOCACHE, 1); /* macOS: bypass the cache like O_DIRECT */
#endif
    return fd;
}

/* Sequential sweep; GB/s, or 0.0 when nothing could be measured. */
static double bench_seq(int fd, off_t fsize)
{
    unsigned char *buf   = db_alloc(DB_BLOCK);
    double         t0, t1, bytes = 0.0;
    off_t          off   = 0;
    if (!buf)
        return 0.0;
    t0 = now_sec();
    while (off < fsize && bytes < (double)DB_SEQ_CAP) {
        off_t want = fsize - off;
        if (want > (off_t)DB_BLOCK)
            want = (off_t)DB_BLOCK;
        if (want < (off_t)DB_BLOCK)
            break; /* O_DIRECT needs full blocks; the tail is not probed */
        if (read_at(fd, buf, (size_t)want, off) != (long long)want)
            break;
        off += want;
        bytes += (double)want;
    }
    t1 = now_sec();
    db_free(buf);
    if (bytes <= 0.0 || t1 <= t0)
        return 0.0; /* division-by-zero guard: null, never NaN */
    return bytes / (t1 - t0) / DB_GB;
}

/* Random-offset reads; GB/s, or 0.0 when nothing could be measured. */
static double bench_rand(int fd, off_t fsize)
{
    unsigned char *buf   = db_alloc(DB_BLOCK);
    double         t0, t1, bytes = 0.0;
    int            i;
    if (!buf || fsize < (off_t)DB_BLOCK) {
        db_free(buf);
        return 0.0;
    }
    t0 = now_sec();
    for (i = 0; i < DB_RAND_READS; i++) {
        off_t span = fsize - (off_t)DB_BLOCK;
        /* O_DIRECT needs block-aligned offsets: pick whole blocks. */
        off_t off = span > 0 ? (off_t)(rng_next() % (uint64_t)(span / DB_BLOCK + 1)) * DB_BLOCK : 0;
        if (read_at(fd, buf, DB_BLOCK, off) != (long long)DB_BLOCK)
            break;
        bytes += (double)DB_BLOCK;
    }
    t1 = now_sec();
    db_free(buf);
    if (bytes <= 0.0 || t1 <= t0)
        return 0.0;
    return bytes / (t1 - t0) / DB_GB;
}

/* ------------------------------------------------------------ per drive */

static void bench_drive(Drive *d)
{
    struct stat st;
    d->readable   = 0;
    d->err[0]     = '\0';
    d->fd         = -1;
    d->seq_gbps   = 0.0;
    d->rand_gbps  = 0.0;
    if (!path_sane(d->path)) {
        snprintf(d->err, sizeof d->err,
                 "path rejected: empty, >= %d bytes, control chars, or traversal",
                 DB_MAX_PATH - 1);
        return;
    }
    if (stat(d->path, &st) != 0) {
        snprintf(d->err, sizeof d->err, "cannot stat directory: %s", strerror(errno));
        return;
    }
    if (!S_ISDIR(st.st_mode)) {
        snprintf(d->err, sizeof d->err, "not a directory");
        return;
    }
    if (!find_probe_file(d->path, d->file, sizeof d->file, &d->fsize)) {
        snprintf(d->err, sizeof d->err, "no readable shard file >= %u bytes", DB_BLOCK);
        return;
    }
    d->fd = open_probe(d->file);
    if (d->fd < 0) {
        snprintf(d->err, sizeof d->err, "cannot open probe file: %s", strerror(errno));
        return;
    }
    d->readable  = 1;
    d->seq_gbps  = bench_seq(d->fd, d->fsize);
    d->rand_gbps = bench_rand(d->fd, d->fsize);
}

/* --------------------------------------------------------------- weights */

/* COLI_DISK_WEIGHTS: comma list of positive integers, primary first.
 * Returns the count, or 0 when unset/malformed/count-mismatched (a
 * malformed list is ignored, never fatal — equal shares stay the default). */
static int parse_weights(const char *env, int nd, int *w)
{
    char  *dup, *tokens[DB_MAX_DIRS * 2];
    int    n, i;
    if (!env || !*env || nd <= 0)
        return 0;
    dup = db_strdup(env);
    if (!dup)
        return 0;
    n = split_list(dup, tokens, DB_MAX_DIRS * 2);
    if (n != nd) {
        free(dup);
        return 0;
    }
    for (i = 0; i < n; i++) {
        char *endp;
        long  v = strtol(tokens[i], &endp, 10);
        if (*tokens[i] == '\0' || *endp != '\0' || v <= 0 || v > 1000000) {
            free(dup);
            return 0;
        }
        w[i] = (int)v;
    }
    free(dup);
    return n;
}

/* Normalized measured GB/s -> integer shares >= 1, primary first.
 * Writes w[0..nd-1] (0 = drive does not participate). Returns the number
 * of participating drives, or 0 when fewer than two are measurable. */
static int propose_weights(Drive *ds, int nd, int *w)
{
    int    i, n = 0;
    double min = 0.0;
    for (i = 0; i < nd; i++)
        w[i] = 0;
    for (i = 0; i < nd; i++) {
        double v = ds[i].readable
                       ? (ds[i].seq_gbps > 0.0 ? ds[i].seq_gbps : ds[i].rand_gbps)
                       : 0.0;
        if (v <= 0.0)
            continue;
        n++;
        if (min <= 0.0 || v < min)
            min = v;
    }
    if (n < 2 || min <= 0.0)
        return 0;
    for (i = 0; i < nd; i++) {
        double v = ds[i].readable
                       ? (ds[i].seq_gbps > 0.0 ? ds[i].seq_gbps : ds[i].rand_gbps)
                       : 0.0;
        int    share;
        if (v <= 0.0)
            continue;
        share = (int)(v / min + 0.5);
        if (share > 1000000)
            share = 1000000; /* same bound parse_weights enforces */
        w[i]  = share < 1 ? 1 : share;
    }
    return n;
}

/* Replay mirror_policy.h's weighted round-robin over ONE batch of misses
 * (DB_BATCH_SLOTS slots; the batch-to-batch cursor continuation is moot for
 * a single batch). Each slot reads one block from the drive the weights
 * assign to it. Returns aggregate GB/s, or 0.0 when it cannot run. */
static double engine_mode_replay(Drive *ds, int nd, const int *w)
{
    unsigned char *buf;
    int            total_w = 0, i, slot, live = 0;
    double         t0, t1, bytes = 0.0;
    for (i = 0; i < nd; i++) {
        if (w[i] > 0 && ds[i].fd >= 0 && ds[i].fsize >= (off_t)DB_BLOCK) {
            total_w += w[i];
            live++;
        }
    }
    if (live < 2 || total_w <= 0)
        return 0.0;
    buf = db_alloc(DB_BLOCK);
    if (!buf)
        return 0.0;
    t0 = now_sec();
    for (slot = 0; slot < DB_BATCH_SLOTS; slot++) {
        int acc = (int)((uint64_t)slot * (uint64_t)total_w / (uint64_t)DB_BATCH_SLOTS);
        int cum = 0, pick = -1;
        for (i = 0; i < nd; i++) {
            if (w[i] <= 0 || ds[i].fd < 0 || ds[i].fsize < (off_t)DB_BLOCK)
                continue;
            cum += w[i];
            if (acc < cum) {
                pick = i;
                break;
            }
        }
        if (pick < 0)
            break;
        {
            off_t span = ds[pick].fsize - (off_t)DB_BLOCK;
            /* block-aligned like bench_rand: O_DIRECT offsets must align */
            off_t off  = span > 0 ? (off_t)(rng_next() % (uint64_t)(span / DB_BLOCK + 1)) * DB_BLOCK : 0;
            if (read_at(ds[pick].fd, buf, DB_BLOCK, off) != (long long)DB_BLOCK)
                break;
            bytes += (double)DB_BLOCK;
        }
    }
    t1 = now_sec();
    db_free(buf);
    if (bytes <= 0.0 || t1 <= t0)
        return 0.0;
    return bytes / (t1 - t0) / DB_GB;
}

/* ------------------------------------------------------------------ json */

static void json_str(const char *s)
{
    const unsigned char *p;
    fputc('"', stdout);
    for (p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", stdout); break;
        case '\\': fputs("\\\\", stdout); break;
        case '\n': fputs("\\n", stdout); break;
        case '\r': fputs("\\r", stdout); break;
        case '\t': fputs("\\t", stdout); break;
        default:
            if (*p < 0x20)
                fprintf(stdout, "\\u%04x", (unsigned)*p);
            else
                fputc((int)*p, stdout);
        }
    }
    fputc('"', stdout);
}

static void emit_num(double v, int ok)
{
    if (ok && v > 0.0)
        fprintf(stdout, "%.3f", v);
    else
        fputs("null", stdout);
}

/* ------------------------------------------------------------------ main */

int main(int argc, char **argv)
{
    Drive       drives[DB_MAX_DIRS * 2];
    char       *tokens[DB_MAX_DIRS * 2];
    int         weights[DB_MAX_DIRS * 2];
    int         nd = 0, i, nread = 0, nprop = 0, nw = 0;
    int         mirrored, have_engine = 0;
    double      engine_gbps = 0.0;
    const char *env;
    char       *dup;

    memset(drives, 0, sizeof drives);
    memset(weights, 0, sizeof weights);

    /* Primary dirs: argv overrides COLI_MODEL_DIRS (handy for tests). */
    env = getenv("COLI_MODEL_DIRS");
    if (argc > 1) {
        for (i = 1; i < argc && nd < DB_MAX_DIRS; i++) {
            if (!path_sane(argv[i]))
                continue;
            snprintf(drives[nd].path, sizeof drives[nd].path, "%s", argv[i]);
            drives[nd].mirror = 0;
            drives[nd].fd     = -1;
            nd++;
        }
    } else if (env && *env) {
        dup = db_strdup(env);
        if (dup) {
            int n = split_list(dup, tokens, DB_MAX_DIRS);
            for (i = 0; i < n && nd < DB_MAX_DIRS; i++) {
                if (!path_sane(tokens[i]))
                    continue;
                snprintf(drives[nd].path, sizeof drives[nd].path, "%s", tokens[i]);
                drives[nd].mirror = 0;
                drives[nd].fd     = -1;
                nd++;
            }
            free(dup);
        }
    }

    /* Mirrors: COLI_MODEL_MIRROR, legacy alias SNAP_MIRROR. */
    env = getenv("COLI_MODEL_MIRROR");
    if (!env || !*env)
        env = getenv("SNAP_MIRROR");
    if (env && *env) {
        dup = db_strdup(env);
        if (dup) {
            int n = split_list(dup, tokens, DB_MAX_DIRS);
            for (i = 0; i < n && nd < DB_MAX_DIRS * 2; i++) {
                if (!path_sane(tokens[i]))
                    continue;
                snprintf(drives[nd].path, sizeof drives[nd].path, "%s", tokens[i]);
                drives[nd].mirror = 1;
                drives[nd].fd     = -1;
                nd++;
            }
            free(dup);
        }
    }

    for (i = 0; i < nd; i++)
        bench_drive(&drives[i]);
    for (i = 0; i < nd; i++)
        if (drives[i].readable)
            nread++;

    /* Weights: COLI_DISK_WEIGHTS when it parses and covers every drive,
     * else the measured proposal (needs >= 2 measurable drives). */
    nw = parse_weights(getenv("COLI_DISK_WEIGHTS"), nd, weights);
    if (!nw)
        nprop = propose_weights(drives, nd, weights);

    mirrored = nread >= 2;
    if (mirrored) {
        engine_gbps = engine_mode_replay(drives, nd, weights);
        have_engine = engine_gbps > 0.0;
    }

    /* schema_version 1 report (plan MS2 schema_contract). */
    fputs("{\"schema_version\":1,\"mirrored\":", stdout);
    fputs(mirrored ? "true" : "false", stdout);
    fputs(",\"drives\":[", stdout);
    for (i = 0; i < nd; i++) {
        if (i)
            fputs(",", stdout);
        fputs("{\"path\":", stdout);
        json_str(drives[i].path);
        fputs(",\"role\":", stdout);
        json_str(drives[i].mirror ? "mirror" : "primary");
        fputs(",\"seq_gbps\":", stdout);
        emit_num(drives[i].seq_gbps, drives[i].readable);
        fputs(",\"rand_gbps\":", stdout);
        emit_num(drives[i].rand_gbps, drives[i].readable);
        fputs(",\"readable\":", stdout);
        fputs(drives[i].readable ? "true" : "false", stdout);
        if (drives[i].err[0]) {
            fputs(",\"error\":", stdout);
            json_str(drives[i].err);
        } else {
            fputs(",\"error\":null", stdout);
        }
        fputs("}", stdout);
    }
    fputs("],\"engine_mode_gbps\":", stdout);
    emit_num(engine_gbps, have_engine);
    fputs(",\"weights_proposed\":[", stdout);
    {
        int first = 1;
        for (i = 0; i < nd; i++) {
            if (nprop <= 0 || weights[i] <= 0)
                continue;
            if (!first)
                fputs(",", stdout);
            fprintf(stdout, "%d", weights[i]);
            first = 0;
        }
    }
    fputs("]}\n", stdout);

    for (i = 0; i < nd; i++)
        if (drives[i].fd >= 0)
            close(drives[i].fd);
    return 0;
}