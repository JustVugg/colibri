/* Host-only checks for the SYCL promotion descriptor list. */
#include <stdio.h>
#include <string.h>
#include "../qwen36_expert_upload.h"

enum { SLOT = 32, N = 32 };
typedef struct {
    int n;
    void *dst[6 * N];
    const void *src[6 * N];
    size_t bytes[6 * N];
    const void *last;
} Plan;

static int append(Plan *p, unsigned char *dst, const unsigned char *src,
                  Q36UploadSlot slot, size_t stride, int dst_gap, int src_gap) {
    const size_t parts[6] = {8, 8, 8, 2, 2, 4};
    size_t offset = 0;
    for (int j = 0; j < 6; j++) {
        p->dst[p->n] = dst + offset + (j >= 3 ? dst_gap : 0);
        p->src[p->n] = src + offset + (j >= 3 ? src_gap : 0);
        p->bytes[p->n++] = parts[j];
        offset += parts[j];
    }
    p->n = q36_upload_coalesce(p->n, p->dst, p->src, p->bytes, slot, src, stride, &p->last);
    return p->n;
}

#define CHECK(test) do { if (!(test)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #test); return 1; } } while (0)
int main(void) {
    unsigned char src[N * SLOT], arena[N * SLOT + 2], *dst = arena + 1;
    for (size_t i = 0; i < sizeof src; i++) src[i] = (unsigned char)(i * 37 + 13);
    memset(arena, 0xab, sizeof arena);
    Plan p = {0};
    for (int i = 0; i < N; i++) {
        unsigned char *d = dst + i * SLOT;
        Q36UploadSlot slot = {dst, d, SLOT};
        CHECK(append(&p, d, src + i * SLOT, slot, SLOT, 0, 0) == 1);
    }
    CHECK(p.bytes[0] == sizeof src);
    memcpy(p.dst[0], p.src[0], p.bytes[0]);
    CHECK(!memcmp(dst, src, sizeof src) && arena[0] == 0xab && arena[sizeof arena - 1] == 0xab);

    /* Adjacency alone is insufficient. Neither separately allocated tensors
     * nor a change of arena may merge even if addresses happen to line up. */
    Q36UploadSlot a = {dst, dst, SLOT}, b = {dst + SLOT, dst + SLOT, SLOT};
    p = (Plan){0};
    CHECK(append(&p, dst, src, a, SLOT, 0, 0) == 1);
    CHECK(append(&p, dst + SLOT, src + SLOT, b, SLOT, 0, 0) == 2);
    CHECK(append(&p, dst, src, (Q36UploadSlot){0}, SLOT, 0, 0) == 8);
    CHECK(!p.last);

    /* A skipped destination slot, a gap in staging, or a duplicate slot
     * stays separate. Each expert's six views still fit in one upload. */
    b.arena = dst;
    b.slot = dst + 2 * SLOT;
    p = (Plan){0};
    CHECK(append(&p, dst, src, a, SLOT, 0, 0) == 1);
    CHECK(append(&p, dst + 2 * SLOT, src + SLOT, b, SLOT, 0, 0) == 2);
    CHECK(append(&p, dst + 2 * SLOT, src + 2 * SLOT, b, SLOT, 0, 0) == 3);
    b.slot = dst + 3 * SLOT;
    CHECK(append(&p, dst + 3 * SLOT, src + 4 * SLOT, b, SLOT, 0, 0) == 4);

    /* Wrong slot, internal padding, short buffers and a hole on either side
     * keep all six original descriptors. */
    p = (Plan){0};
    CHECK(append(&p, dst, src, b, SLOT, 0, 0) == 6);
    CHECK(append(&p, dst, src, a, SLOT, 1, 0) == 12);
    CHECK(p.dst[9] == dst + 25 && p.src[9] == src + 24 && p.bytes[9] == 2);
    CHECK(append(&p, dst, src, a, SLOT, 0, 1) == 18);
    CHECK(append(&p, dst, src, a, SLOT - 1, 0, 0) == 24);
    a.bytes = SLOT - 1;
    CHECK(append(&p, dst, src, a, SLOT, 0, 0) == 30);
    CHECK(!p.last);
    puts("PASS Qwen3.6 contiguous and disjoint expert uploads");
    return 0;
}
