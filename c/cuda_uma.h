/* cuda_uma.h: what a device that shares the host's memory (cudaDevAttrIntegrated: GB10, Jetson) has free.
 * cudaMemGetInfo's free there is the kernel's MemFree, where the page cache counts as used: after a model's files
 * were read a GB10 with 100 GB available said 19.9 GB free, and the expert tier sized itself to that. The kernel
 * hands the page cache back to an allocation, so what the host can give (MemAvailable) is the device's free too. */
#ifndef COLI_CUDA_UMA_H
#define COLI_CUDA_UMA_H
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static inline size_t coli_uma_free(size_t fr) {
    /* NVIDIA's only: an AMD APU's HIP allocations come from its carve-out first, which MemAvailable does not describe */
#if defined(__linux__) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return fr;
    char line[128];
    unsigned long long kb = 0;
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, "MemAvailable:", 13)) { kb = strtoull(line + 13, NULL, 10); break; }
    fclose(f);
    size_t av = (size_t)kb * 1024u;
    return av > fr ? av : fr;
#else
    return fr;
#endif
}
#endif
