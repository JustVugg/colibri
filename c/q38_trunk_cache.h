/* Pre-quantized int8 trunk binary cache for qwen38 (Q38_TRUNK_CACHE=<file>).
 *
 * Eliminates reading 7.93 GiB of BF16 trunk weights from dozens of safetensors
 * shards and re-quantizing all 553 matrices to int8 on every startup.
 * Cryptographically fingerprinted by SHA-256(model.safetensors.index.json) so
 * any checkpoint change invalidates and rebuilds the cache automatically.
 * Bit-exact to q38_trunk_quantize(): stores the exact int8 rows + fp32 scales.
 */
#ifndef Q38_TRUNK_CACHE_H
#define Q38_TRUNK_CACHE_H

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "compat.h"
#include "evidence_digest.h"

#define Q38_TC_MAGIC0 0x54383351u           /* "Q38T" */
#define Q38_TC_VER    1u
#define Q38_TC_TAIL   UINT64_C(0x38335154454E4421)

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_entries;
    uint32_t reserved;
    uint8_t  index_sha[32];
    uint64_t total_bytes;
    uint64_t tail_magic;
} Q38TcHeader;

typedef struct {
    char     name[128];
    int32_t  rows;
    int32_t  cols;
    uint64_t q8_off;
    uint64_t sc_off;
} Q38TcEntry;

typedef struct {
    int active;
    int hit;
    int fd;
    char path[2048];
    uint8_t index_sha[32];
    uint32_t n_entries;
    Q38TcEntry *entries;
    uint64_t hits;
    uint64_t hit_bytes;
} Q38TrunkCache;

static Q38TrunkCache g_q38_tc = {0, 0, -1, "", {0}, 0, NULL, 0, 0};

static int q38_tc_entry_cmp(const void *a, const void *b) {
    return strcmp(((const Q38TcEntry *)a)->name, ((const Q38TcEntry *)b)->name);
}

static int q38_tc_hash_index(const char *snap, uint8_t out[32]) {
    char ip[2048];
    snprintf(ip, sizeof ip, "%s/model.safetensors.index.json", snap);
    FILE *f = fopen(ip, "rb");
    if (!f) {
        snprintf(ip, sizeof ip, "%s/model.safetensors", snap);
        f = fopen(ip, "rb");
        if (!f) return -1;
        unsigned char head[65536];
        size_t n = fread(head, 1, sizeof head, f);
        fclose(f);
        if (!n) return -1;
        EvidenceSha256 s;
        evidence_sha256_init(&s);
        evidence_sha256_update(&s, head, n);
        evidence_sha256_final(&s, out);
        return 0;
    }
    EvidenceSha256 s;
    evidence_sha256_init(&s);
    unsigned char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) evidence_sha256_update(&s, buf, n);
    fclose(f);
    evidence_sha256_final(&s, out);
    return 0;
}

static int q38_tc_pread_all(int fd, void *dst, size_t n, uint64_t off) {
    unsigned char *p = (unsigned char *)dst;
    size_t done = 0;
    while (done < n) {
        size_t chunk = n - done > 0x40000000u ? 0x40000000u : (n - done);
        ssize_t r = pread(fd, p + done, chunk, (off_t)(off + done));
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static void q38_tc_close(void) {
    if (g_q38_tc.fd >= 0) { close(g_q38_tc.fd); g_q38_tc.fd = -1; }
    free(g_q38_tc.entries);
    g_q38_tc.entries = NULL;
    g_q38_tc.n_entries = 0;
    g_q38_tc.hit = 0;
    g_q38_tc.active = 0;
    g_q38_tc.hits = 0;
    g_q38_tc.hit_bytes = 0;
}

static void q38_tc_open(const char *snap) {
    q38_tc_close();
    const char *env = getenv("Q38_TRUNK_CACHE");
    if (!env || !*env || (env[0] == '0' && !env[1])) return;
    /* Only active when CPU/GPU int8 trunk is enabled (never bypass BF16 reference runs). */
    const char *ci8 = getenv("Q38_TRUNK_CPU_INT8");
    if (ci8 && ci8[0] == '0' && !ci8[1]) return;
    if (q38_tc_hash_index(snap, g_q38_tc.index_sha) != 0) return;
    snprintf(g_q38_tc.path, sizeof g_q38_tc.path, "%s", env);
    g_q38_tc.active = 1;

    int fd = open(g_q38_tc.path, COMPAT_O_RDONLY);
    if (fd < 0) return;
    Q38TcHeader hdr;
    if (q38_tc_pread_all(fd, &hdr, sizeof hdr, 0) != 0 ||
        hdr.magic != Q38_TC_MAGIC0 || hdr.version != Q38_TC_VER ||
        hdr.n_entries == 0 || hdr.n_entries > 4096u ||
        hdr.tail_magic != Q38_TC_TAIL ||
        memcmp(hdr.index_sha, g_q38_tc.index_sha, 32u) != 0) {
        close(fd);
        return;
    }
    /* Verify trailing magic at exact declared EOF */
    uint64_t tail = 0;
    if (hdr.total_bytes < sizeof(Q38TcHeader) + 8u ||
        q38_tc_pread_all(fd, &tail, 8u, hdr.total_bytes - 8u) != 0 ||
        tail != Q38_TC_TAIL) {
        close(fd);
        return;
    }
    size_t tab_bytes = (size_t)hdr.n_entries * sizeof(Q38TcEntry);
    Q38TcEntry *ents = (Q38TcEntry *)malloc(tab_bytes);
    if (!ents || q38_tc_pread_all(fd, ents, tab_bytes, sizeof hdr) != 0) {
        free(ents);
        close(fd);
        return;
    }
    qsort(ents, hdr.n_entries, sizeof(Q38TcEntry), q38_tc_entry_cmp);
    g_q38_tc.fd = fd;
    g_q38_tc.n_entries = hdr.n_entries;
    g_q38_tc.entries = ents;
    g_q38_tc.hit = 1;
}

static int q38_tc_try_load(const char *name, int rows, int cols, int8_t **q8_out, float **sc_out) {
    if (!g_q38_tc.hit || !name || strlen(name) >= 128u) return 0;
    Q38TcEntry key;
    memset(&key, 0, sizeof key);
    snprintf(key.name, sizeof key.name, "%s", name);
    const Q38TcEntry *e = (const Q38TcEntry *)bsearch(
        &key, g_q38_tc.entries, g_q38_tc.n_entries, sizeof(Q38TcEntry), q38_tc_entry_cmp);
    if (!e || e->rows != rows || e->cols != cols) return 0;
    size_t qbytes = (size_t)rows * (size_t)cols;
    size_t sbytes = (size_t)rows * sizeof(float);
    int8_t *q8 = (int8_t *)malloc(qbytes);
    float *sc = (float *)malloc(sbytes);
    if (!q8 || !sc) { free(q8); free(sc); return 0; }
    if (q38_tc_pread_all(g_q38_tc.fd, q8, qbytes, e->q8_off) != 0 ||
        q38_tc_pread_all(g_q38_tc.fd, sc, sbytes, e->sc_off) != 0) {
        free(q8); free(sc);
        return 0;
    }
    *q8_out = q8;
    *sc_out = sc;
    __atomic_fetch_add(&g_q38_tc.hits, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_q38_tc.hit_bytes, (uint64_t)(qbytes + sbytes), __ATOMIC_RELAXED);
    return 1;
}

static void q38_tc_save(int n_trunk, const char *const *names, const int *rows, const int *cols,
                        const int8_t *const *q8s, const float *const *scs) {
    if (!g_q38_tc.active || g_q38_tc.hit || n_trunk <= 0) return;
    double t0 = now_s();
    char tmp[2080];
    snprintf(tmp, sizeof tmp, "%s.tmp", g_q38_tc.path);
    FILE *f = fopen(tmp, "wb");
    if (!f) {
        fprintf(stderr, "[qwen38] trunk cache: cannot create %s\n", tmp);
        return;
    }
    setvbuf(f, NULL, _IOFBF, 4 << 20);
    Q38TcEntry *ents = (Q38TcEntry *)calloc((size_t)n_trunk, sizeof(Q38TcEntry));
    if (!ents) { fclose(f); remove(tmp); return; }
    int valid = 0;
    for (int i = 0; i < n_trunk; i++) {
        if (!names[i] || !q8s[i] || !scs[i] || strlen(names[i]) >= 128u) continue;
        snprintf(ents[valid].name, sizeof ents[valid].name, "%s", names[i]);
        ents[valid].rows = rows[i];
        ents[valid].cols = cols[i];
        valid++;
    }
    if (valid <= 0) { free(ents); fclose(f); remove(tmp); return; }

    Q38TcHeader hdr;
    memset(&hdr, 0, sizeof hdr);
    hdr.magic = Q38_TC_MAGIC0;
    hdr.version = Q38_TC_VER;
    hdr.n_entries = (uint32_t)valid;
    memcpy(hdr.index_sha, g_q38_tc.index_sha, 32u);
    hdr.tail_magic = Q38_TC_TAIL;

    uint64_t off = (uint64_t)sizeof(Q38TcHeader) + (uint64_t)valid * (uint64_t)sizeof(Q38TcEntry);
    off = (off + 63u) & ~UINT64_C(63);
    int k = 0;
    for (int i = 0; i < n_trunk; i++) {
        if (!names[i] || !q8s[i] || !scs[i] || strlen(names[i]) >= 128u) continue;
        ents[k].q8_off = off;
        off += (uint64_t)(size_t)rows[i] * (uint64_t)(size_t)cols[i];
        off = (off + 63u) & ~UINT64_C(63);
        ents[k].sc_off = off;
        off += (uint64_t)(size_t)rows[i] * sizeof(float);
        off = (off + 63u) & ~UINT64_C(63);
        k++;
    }
    hdr.total_bytes = off + 8u;

    int ok = fwrite(&hdr, sizeof hdr, 1, f) == 1 &&
             fwrite(ents, sizeof(Q38TcEntry), (size_t)valid, f) == (size_t)valid;
    unsigned char zeros[64] = {0};
    uint64_t pos = (uint64_t)sizeof(Q38TcHeader) + (uint64_t)valid * (uint64_t)sizeof(Q38TcEntry);
    k = 0;
    for (int i = 0; ok && i < n_trunk; i++) {
        if (!names[i] || !q8s[i] || !scs[i] || strlen(names[i]) >= 128u) continue;
        size_t pad1 = (size_t)(ents[k].q8_off - pos);
        if (pad1) ok = fwrite(zeros, 1, pad1, f) == pad1;
        size_t qb = (size_t)rows[i] * (size_t)cols[i];
        if (ok) ok = fwrite(q8s[i], 1, qb, f) == qb;
        pos = ents[k].q8_off + qb;
        size_t pad2 = (size_t)(ents[k].sc_off - pos);
        if (ok && pad2) ok = fwrite(zeros, 1, pad2, f) == pad2;
        size_t sb = (size_t)rows[i] * sizeof(float);
        if (ok) ok = fwrite(scs[i], 1, sb, f) == sb;
        pos = ents[k].sc_off + sb;
        k++;
    }
    size_t pad3 = ok ? (size_t)(off - pos) : 0;
    if (ok && pad3) ok = fwrite(zeros, 1, pad3, f) == pad3;
    uint64_t tail = Q38_TC_TAIL;
    if (ok) ok = fwrite(&tail, 8, 1, f) == 1;
    if (ok) ok = fflush(f) == 0;
    fclose(f);
    free(ents);
    if (!ok) {
        remove(tmp);
        fprintf(stderr, "[qwen38] trunk cache: write failed\n");
        return;
    }
    remove(g_q38_tc.path);
    if (rename(tmp, g_q38_tc.path) != 0) {
        remove(tmp);
        fprintf(stderr, "[qwen38] trunk cache: rename failed\n");
        return;
    }
    fprintf(stderr, "[qwen38] trunk cache saved: %s (%d matrices, %.2f GiB in %.2fs)\n",
            g_q38_tc.path, valid, (double)hdr.total_bytes / 1073741824.0, now_s() - t0);
}

#endif /* Q38_TRUNK_CACHE_H */
