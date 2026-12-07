/* Qualification-only raw checkpoint records. Included ONLY in a
 * C30E_FIRST_DIVERGENCE build; never linked into the ordinary engine.
 * A record is a 24-byte native little-endian header followed by exact bytes.
 * All writes are checked: partial captures are unusable, not evidence. */
#ifndef C30E_E1_QUAL_CAPTURE_H
#define C30E_E1_QUAL_CAPTURE_H
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef struct {
    uint32_t magic, kind;
    int32_t pos, layer, row;
    uint32_t bytes;
} C30eQualRecord;
enum { C30E_QUAL_MAGIC = 0x51314543,
       C30E_QUAL_META = 1, C30E_QUAL_IDS, C30E_QUAL_ROUTE_IDS,
       C30E_QUAL_ROUTE_WEIGHTS, C30E_QUAL_K, C30E_QUAL_V,
       C30E_QUAL_REC, C30E_QUAL_CONV, C30E_QUAL_LOGITS, C30E_QUAL_DONE };
static FILE *c30e_qual_file;

static int c30e_qual_pos(void) {
    const char *path = getenv("C30E_QUAL_CAPTURE");
    const char *s = getenv("C30E_QUAL_END");
    if (!path || path[0] != '/' || !s || !*s) return -1;
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    return errno || *end || n < 1 || n > INT_MAX ? -1 : (int)n;
}

static void c30e_qual_write(uint32_t kind, int pos, int layer, int row,
                            const void *data, size_t bytes) {
    if (bytes > UINT32_MAX || (bytes && !data)) abort();
    if (!c30e_qual_file) {
        /* The caller must supply a fresh private absolute file, not an
         * existing trace; exclusive creation prevents evidence concatenation. */
        const char *path = getenv("C30E_QUAL_CAPTURE");
        if (!path || path[0] != '/') abort();
        int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0 || !(c30e_qual_file = fdopen(fd, "wb"))) abort();
    }
    C30eQualRecord h = { C30E_QUAL_MAGIC, kind, pos, layer, row, (uint32_t)bytes };
    if (fwrite(&h, sizeof h, 1, c30e_qual_file) != 1 ||
        (bytes && fwrite(data, 1, bytes, c30e_qual_file) != bytes))
        abort();
}
static void c30e_qual_finish(int pos) {
    c30e_qual_write(C30E_QUAL_DONE, pos, -1, -1, NULL, 0);
    if (fflush(c30e_qual_file) || fclose(c30e_qual_file)) abort();
    c30e_qual_file = NULL;
}
#endif
