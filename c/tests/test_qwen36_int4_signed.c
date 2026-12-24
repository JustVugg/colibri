/* Reconstruct individual logical nibbles independently of the pair conversion. */
#include <stdio.h>
#include "../qwen36_int4_signed.h"

typedef void (*Pack)(uint8_t *, const uint8_t *, size_t);
enum { MAX_BYTES = 524288, GUARD = 64 };
static uint8_t src[MAX_BYTES + 2*GUARD], in[MAX_BYTES + 2*GUARD];
static uint8_t expected[MAX_BYTES + 2*GUARD], got[MAX_BYTES + 2*GUARD];

static int check(Pack pack, size_t bytes, int offset, int inplace) {
    const size_t a = GUARD + offset, b = inplace ? a : (size_t)GUARD + (63 - offset);
    memset(src, 0x3e, sizeof src);
    for (size_t i = 0; i < bytes; i += 2) {
        /* All 65,536 pairs and a different pattern across adjacent blocks. */
        unsigned x = (unsigned)(i / 2) * 40503u + 12345u;
        src[a + i] = (uint8_t)x;
        src[a + i + 1] = (uint8_t)(x >> 8);
    }
    memcpy(in, src, sizeof in);
    memset(got, 0xa5, sizeof got);
    if (inplace) memcpy(got, src, sizeof got);
    memcpy(expected, got, sizeof got);
    memset(expected + b, 0, bytes);
    for (size_t block = 0; block < bytes; block += 32)
        for (int j = 0; j < 64; ++j) {
            unsigned v = (src[a + block + j%32] >> (j >= 32 ? 4 : 0)) & 15;
            expected[b + block + j/2] |= (uint8_t)(((v + 8) & 15) << (4 * (j & 1)));
        }
    pack(got + b, inplace ? got + a : in + a, bytes);
    return !memcmp(got, expected, sizeof got) && !memcmp(src, in, sizeof src);
}

static int exercise(Pack pack, const char *name) {
    const size_t sizes[] = {0, 32, 64, 96, 224, 256, 4096, MAX_BYTES - 32, MAX_BYTES};
    for (size_t s = 0; s < sizeof sizes / sizeof *sizes; ++s)
        for (int offset = 0; offset < 64; offset += 7)
            for (int inplace = 0; inplace <= 1; ++inplace)
                if (!check(pack, sizes[s], offset, inplace)) {
                    fprintf(stderr, "FAIL %s bytes=%zu offset=%d inplace=%d\n",
                            name, sizes[s], offset, inplace);
                    return 1;
                }
    printf("PASS qwen36 signed INT4 %s\n", name);
    return 0;
}

int main(void) {
    int fails = exercise(qt_int4_scalar, "scalar");
    fails += exercise(planar_to_pairs_signed, "dispatch");
#ifdef QT_INT4_X86
    if (__builtin_cpu_supports("avx2")) {
        fails += exercise(qt_int4_avx2, "AVX2");
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))
            fails += exercise(qt_int4_avx512, "AVX-512BW");
    }
#endif
    return !!fails;
}
