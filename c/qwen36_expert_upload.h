#ifndef QWEN36_EXPERT_UPLOAD_H
#define QWEN36_EXPERT_UPLOAD_H

#include <stddef.h>
#include <stdint.h>

/* Only the native INT4 arena guarantees that all six views share one allocation. */
typedef struct {
    const void *arena;
    const void *slot;
    size_t bytes;
} Q36UploadSlot;

/* Try to fold the last six descriptors into a single slot upload. The caller
 * stages the entire step in one buffer. Join consecutive slots only within the
 * same device arena, in submission order, and never copy alignment padding. */
static inline int q36_upload_coalesce(int n, void **dst, const void **src, size_t *bytes,
                                      Q36UploadSlot target, const void *stage, size_t stride,
                                      const void **last_arena) {
    const void *previous = *last_arena;
    *last_arena = NULL;
    if (n < 6 || !target.arena || !target.slot || !stage) return n;
    const int first = n - 6;
    size_t used = 0;
    for (int i = first; i < n; i++) {
        if (!bytes[i] || bytes[i] > target.bytes - used || bytes[i] > stride - used ||
            dst[i] != (const char *)target.slot + used || src[i] != (const char *)stage + used)
            return n;
        used += bytes[i];
    }
    *last_arena = target.arena;
    if (first && previous == target.arena && bytes[first - 1] <= SIZE_MAX - used &&
        (const char *)dst[first - 1] + bytes[first - 1] == target.slot &&
        (const char *)src[first - 1] + bytes[first - 1] == stage) {
        bytes[first - 1] += used;
        return first;
    }
    bytes[first] = used;
    return first + 1;
}
#endif
