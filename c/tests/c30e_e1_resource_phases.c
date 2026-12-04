/* C30e E1 diagnostic resource-phase fixture.
 *
 * Separates, in one bounded process, the memory attributable to:
 *   cpu_baseline   - ordinary host allocation/touch/compute (no Metal)
 *   metal_init     - coli_metal_init() device/pipelines/small constant buffers
 *   registration   - coli_metal_register_ranges() over a SMALL file mapping
 *   execution      - one tiny real GPU dispatch (coli_metal_add) + scratch
 *   teardown       - unregister + coli_metal_shutdown()
 *
 * No model is loaded, no engine policy is changed, and every allocation is
 * capped below. It uses only the existing public backend API and the existing
 * coli_metal_mem_info() instrumentation. PHASE lines are machine-readable and
 * flushed so an external harness can sample system free%/swap per phase.
 */
#include "../backend_metal.h"
#include "../ggml_quants.h"
#include <limits.h>
#include <mach/mach.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static size_t bounded(const char *name, long dflt, long cap) {
    const char *e = getenv(name);
    long v = e && *e ? strtol(e, NULL, 10) : dflt;
    if (v < 0) v = 0;
    if (v > cap) v = cap;
    return (size_t)v;
}

static unsigned long long rss_bytes(void) {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &n) != KERN_SUCCESS)
        return 0;
    return (unsigned long long)info.resident_size;
}

static void gpu_info(unsigned long long *used, unsigned long long *total) {
    size_t u = (size_t)*used, t = (size_t)*total;
    if (coli_metal_mem_info(&u, &t)) {
        *used = u;
        *total = t;
    }
}

static void phase(const char *name, const char *mark, unsigned long long used,
                  unsigned long long total, const char *extra) {
    printf("PHASE %s %s rss=%llu gpu_used=%llu gpu_total=%llu%s%s\n",
           name, mark, rss_bytes(), used, total, extra ? " " : "", extra ? extra : "");
    fflush(stdout);
}

int main(void) {
    const size_t page = 16384;
    const size_t cpu_bytes = bounded("C30E_RES_CPU_MIB", 4, 64) << 20;
    const size_t map_bytes = bounded("C30E_RES_MAP_MIB", 8, 64) << 20;
    const size_t elems = bounded("C30E_RES_ELEMS", 262144, 1048576);
    const int iters = (int)bounded("C30E_RES_ITERS", 4, 32);
    const int touch = (int)bounded("C30E_RES_TOUCH", 0, 1);
    unsigned long long used = 0, total = 0, cpu_sum = 0;
    float *a = NULL, *y = NULL;

    printf("LIMITS cpu_bytes=%zu map_bytes=%zu elems=%zu iters=%d touch=%d\n",
           cpu_bytes, map_bytes, elems, iters, touch);
    fflush(stdout);

    /* 1. CPU baseline: allocate, fault in, do real work, then free. */
    phase("cpu_baseline", "begin", used, total, "");
    if (cpu_bytes) {
        volatile unsigned char *p = (volatile unsigned char *)malloc(cpu_bytes);
        if (!p) { puts("PHASE cpu_baseline error alloc=1"); return 1; }
        memset((void *)p, 0x5a, cpu_bytes);
        for (size_t i = 0; i < cpu_bytes; i += page) cpu_sum += p[i];
        free((void *)p);
    }
    char extra[80];
    snprintf(extra, sizeof extra, "checksum=%llu", cpu_sum);
    phase("cpu_baseline", "end", used, total, extra);

    /* 2. Metal initialization only. */
    phase("metal_init", "begin", used, total, "");
    int ready = coli_metal_init();
    gpu_info(&used, &total);
    snprintf(extra, sizeof extra, "ready=%d available=%d", ready, coli_metal_available());
    phase("metal_init", "end", used, total, extra);

    /* 3. Registration of two small page-aligned ranges from a file mapping.
     * The synthetic IQ2_XXS weights are written to the FILE before mapping, so
     * registration metadata cannot fault the pages in; only a later GPU read
     * does. A separate host copy supplies the CPU reference without touching
     * the mapping. */
    FILE *file = NULL;
    void *base = MAP_FAILED;
    ColiMetalRange ranges[2];
    int nrange = 0, reg_ok = 0;
    const int iw = 256, io = 2;
    const size_t wbytes = (size_t)io * ((size_t)iw / 256) * 66;
    uint8_t wref[132];
    if (wbytes > sizeof wref) return 1;
    for (size_t j = 0; j < wbytes; j++) wref[j] = (uint8_t)(11 + j * 37);
    for (size_t r = 0; r < (size_t)io; r++)
        for (size_t b = 0; b < (size_t)(iw / 256); b++) {
            uint8_t *s = wref + r * (size_t)(iw / 256) * 66 + b * 66;
            s[0] = 0x00; s[1] = 0x3c;  /* finite f16 1.0 */
        }
    phase("registration", "begin", used, total, "");
    if (ready && map_bytes >= 2 * page && wbytes <= map_bytes) {
        file = tmpfile();
        if (file && !ftruncate(fileno(file), (off_t)map_bytes) &&
            pwrite(fileno(file), wref, wbytes, 0) == (ssize_t)wbytes) {
            base = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                        fileno(file), 0);
            if (base != MAP_FAILED) {
                if (touch) memset(base, 0x3c, map_bytes);
                ranges[0] = (ColiMetalRange){base, map_bytes / 2};
                ranges[1] = (ColiMetalRange){(char *)base + map_bytes / 2, map_bytes / 2};
                nrange = 2;
                reg_ok = coli_metal_register_ranges(ranges, (size_t)nrange);
                gpu_info(&used, &total);
                snprintf(extra, sizeof extra, "ranges=%d registered=%d touched=%d",
                         nrange, reg_ok, touch);
                phase("registration", "end", used, total, extra);
            }
        }
    }
    if (nrange == 0) {
        snprintf(extra, sizeof extra, "ranges=0 registered=0 skipped=1");
        phase("registration", "end", used, total, extra);
    }

    /* 4. Actual GPU dispatch (small input/output + managed scratch per call). */
    phase("execution", "begin", used, total, "");
    int dispatch_ok = 0;
    if (ready && elems) {
        a = (float *)malloc(elems * sizeof(float));
        y = (float *)calloc(elems, sizeof(float));
        if (a && y) {
            for (size_t i = 0; i < elems; i++) a[i] = (float)(i & 1023) * 0.001f;
            for (int k = 0; k < iters; k++) dispatch_ok = coli_metal_add(y, a, elems);
            float last = y[elems / 2];
            gpu_info(&used, &total);
            snprintf(extra, sizeof extra, "ok=%d last=%.9g", dispatch_ok, last);
            phase("execution", "end", used, total, extra);
        }
    }
    if (!elems || !ready) {
        snprintf(extra, sizeof extra, "ok=0 skipped=1");
        phase("execution", "end", used, total, extra);
    }

    /* 4b. Genuine registered weight read: the SAME existing IQ2 GEMV kernel
     * reads the mapped bytes through the slab registered above, with a NULL
     * tensor handle (no weight copy). Pass 1 includes first page access and
     * first scratch allocation; pass 2 repeats with pages already resident,
     * isolating the transient dispatch contribution. */
    if (nrange && reg_ok && ready && base != MAP_FAILED) {
        float x[256], cpu[2], gpu[2];
        gq_act act;
        memset(&act, 0, sizeof act);
        for (int i = 0; i < iw; i++) x[i] = (float)((i % 17) - 8) * 0.01f;
        int prepared = gq_int_ok(GQ_IQ2_XXS, iw) &&
                       !gq_act_set(&act, x, 1, iw) &&
                       !gq_matmul(cpu, x, wref, GQ_IQ2_XXS, 1, iw, io);
        int in_range = (uintptr_t)base >= (uintptr_t)ranges[0].base &&
                       (uintptr_t)base + wbytes <=
                       (uintptr_t)ranges[0].base + ranges[0].len;
        for (int pass = 0; pass < 2; pass++) {
            const char *name = pass ? "registered_read_repeat" : "registered_read";
            phase(name, "begin", used, total, "");
            int ok = 0, finite = 1, nonzero = 0;
            double diff = 0.0;
            if (prepared && in_range) {
                ok = coli_metal_iq2_xxs_gemv(NULL, gpu, act.q, act.d, base, iw, io);
                if (ok) {
                    for (int j = 0; j < io; j++) {
                        if (!isfinite(gpu[j])) finite = 0;
                        if (gpu[j] != 0.0f) nonzero = 1;
                        double d = fabs((double)gpu[j] - (double)cpu[j]);
                        if (d > diff) diff = d;
                    }
                }
            }
            gpu_info(&used, &total);
            snprintf(extra, sizeof extra,
                     "ok=%d registered=%d in_range=%d finite=%d nonzero=%d cpu_abs_diff=%.9g",
                     ok, reg_ok, in_range, finite, nonzero, diff);
            phase(name, "end", used, total, extra);
        }
        gq_act_free(&act);
    }
    free(a);
    free(y);

    /* 5. Teardown. */
    phase("teardown", "begin", used, total, "");
    for (int i = 0; i < nrange; i++) coli_metal_unregister(ranges[i].base);
    if (base != MAP_FAILED) munmap(base, map_bytes);
    if (file) fclose(file);
    coli_metal_shutdown();
    gpu_info(&used, &total);
    phase("teardown", "end", used, total, "shutdown=1");
    puts("C30E resource phases complete (diagnostic only).");
    return 0;
}
