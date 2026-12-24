/* Direct Qwen3.6-35B text requests have a known upper bound, including
 * generation. Plan once before carving the expert arena. Every attention
 * layer has a complete, head-major FP16 K/V pair in exactly one location. */
#ifndef Q36_KV_LAYOUT_H
#define Q36_KV_LAYOUT_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int positions, devices, host_layers;
} Q36KVLayout;

static inline int q36_layout_parse(Q36KVLayout *p, const char *devices, const char *host,
                                   int prompt, int output, int limit) {
    *p = (Q36KVLayout){0};
    if (!devices && !host) return 1;
    if (!devices || (strcmp(devices, "1") && strcmp(devices, "2") && strcmp(devices, "4")))
        return 0;
    int h = 0;
    if (host) {
        if (!strcmp(host, "10")) h = 10;
        else if (*host >= '0' && *host <= '9' && !host[1]) h = *host - '0';
        else return 0;
    }
    const int d = *devices - '0';
    if (d > 1 && 10 - h < d) return 0;
    if (prompt <= 0 || output < 0 || (int64_t)prompt + output > limit) return 0;
    /* Bound slack without changing the configured positional limit. */
    const int64_t n = ((int64_t)prompt + output + 255) / 256 * 256;
    *p = (Q36KVLayout){n < limit ? (int)n : limit, d, h};
    return 1;
}

static inline int q36_layout_owner(const Q36KVLayout *p, int attention_index) {
    return attention_index >= 10 - p->host_layers ? -1 : attention_index % p->devices;
}

static inline size_t q36_layout_bytes(const Q36KVLayout *p, int positions, int device) {
    int count = 0;
    if (!p->devices || positions < 1) return 0;
    for (int i = 0; i < 10; ++i) count += q36_layout_owner(p, i) == device;
    return (size_t)count * positions * 2u * 2u * 256u * sizeof(uint16_t);
}
#endif
