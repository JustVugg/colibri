/* Included only by the isolated first-divergence build. Little-endian
 * int32/float32 records; see c30e_e1_dump_oracle.py for the reader. */
#ifndef C30E_PREFILL_CAPTURE_H
#define C30E_PREFILL_CAPTURE_H

#include <stdio.h>
#include <stdlib.h>

typedef struct {
    FILE *file;
    int row, experts;
} C30EPrefillCapture;

static _Thread_local C30EPrefillCapture c30e_capture;

static void c30e_capture_write(const void *p, size_t size, size_t count) {
    if (fwrite(p, size, count, c30e_capture.file) != count) {
        perror("C30E capture write");
        exit(2);
    }
}

static int c30e_capture_begin(const char *path, const char *selection, int prefill,
                              int pos, int layer, int rows, int d, int i, int e, int k) {
    if (!path || !*path) return 0;
    int want_pos, want_layer, row, want_rows;
    char extra;
    if (!selection || sscanf(selection, "%d,%d,%d,%d%c", &want_pos,
                             &want_layer, &row, &want_rows, &extra) != 4 ||
        want_pos < 0 || want_layer < 0 || row < 0 || want_rows != 8 || row >= want_rows) {
        fprintf(stderr, "C30E capture: expected position,layer,row,8\n");
        exit(2);
    }
    if (!prefill || pos != want_pos || layer != want_layer || rows != want_rows) return 0;
    if (d <= 0 || d > 4096 || d % 256 || i <= 0 || i > 2048 ||
        e <= 0 || e > 1024 || k <= 0 || k > 16 || k > e) {
        fprintf(stderr, "C30E capture: unsupported dimensions\n");
        exit(2);
    }
    /* Exclusive creation protects even against another process or a repeat
     * invocation. An incomplete file is rejected by the reader. */
    FILE *f = fopen(path, "wbx");
    if (!f) {
        perror("C30E capture exclusive open");
        exit(2);
    }
    c30e_capture = (C30EPrefillCapture){ f, row, 0 };
    int header[] = {pos, layer, row, rows, d, i, e, k};
    c30e_capture_write("C30EPF01", 1, 8);
    c30e_capture_write(header, sizeof(int), 8);
    return 1;
}

static void c30e_capture_finish(int expected_experts) {
    if (c30e_capture.experts != expected_experts) {
        fprintf(stderr, "C30E capture: incomplete IQ2 expert batches (%d/%d)\n",
                c30e_capture.experts, expected_experts);
        exit(2);
    }
    c30e_capture_write("COMPLETE", 1, 8);
    if (fclose(c30e_capture.file)) {
        perror("C30E capture close");
        exit(2);
    }
    c30e_capture = (C30EPrefillCapture){0};
}

#endif
