/* Each 32-byte planar block contains 64 offset-binary INT4 values.
 * Pair adjacent values and flip both sign bits for the SYCL expert arena.
 * The source and destination may coincide. Sizes are whole blocks. */
#ifndef QWEN36_INT4_SIGNED_H
#define QWEN36_INT4_SIGNED_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static void qt_int4_scalar(uint8_t *dst, const uint8_t *src, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 32) {
        uint8_t out[32];
        for (int j = 0; j < 16; ++j) {
            uint8_t a = src[i + 2*j], b = src[i + 2*j + 1];
            out[j]      = (uint8_t)(((a & 15) | (b << 4)) ^ 0x88);
            out[j + 16] = (uint8_t)(((a >> 4) | (b & 0xf0)) ^ 0x88);
        }
        memcpy(dst + i, out, 32);
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define QT_INT4_X86 1
#include <immintrin.h>

/* VPMADDUBSW with weights [1,16] packs two nibbles per word.
 * Every sum is in [0,255], so neither multiply-add nor pack saturates.
 * PACKUS operates in 128-bit lanes. Reorder the middle two 64-bit
 * chunks in each 32-byte block to restore planar element order. */
__attribute__((target("avx2")))
static void qt_int4_avx2(uint8_t *dst, const uint8_t *src, size_t bytes) {
    const __m256i mask = _mm256_set1_epi8(15), w = _mm256_set1_epi16(0x1001);
    const __m256i sign = _mm256_set1_epi8((char)0x88);
    for (size_t i = 0; i < bytes; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i lo = _mm256_maddubs_epi16(_mm256_and_si256(v, mask), w);
        __m256i hi = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), mask), w);
        __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0xd8);
        _mm256_storeu_si256((__m256i *)(dst + i), _mm256_xor_si256(p, sign));
    }
}

__attribute__((target("avx512f,avx512bw")))
static void qt_int4_avx512(uint8_t *dst, const uint8_t *src, size_t bytes) {
    const __m512i mask = _mm512_set1_epi8(15), w = _mm512_set1_epi16(0x1001);
    const __m512i sign = _mm512_set1_epi8((char)0x88);
    size_t i = 0;
    for (; i + 64 <= bytes; i += 64) {
        __m512i v = _mm512_loadu_si512(src + i);
        __m512i lo = _mm512_maddubs_epi16(_mm512_and_si512(v, mask), w);
        __m512i hi = _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(v, 4), mask), w);
        __m512i p = _mm512_permutex_epi64(_mm512_packus_epi16(lo, hi), 0xd8);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(p, sign));
    }
    if (i < bytes) qt_int4_avx2(dst + i, src + i, 32);
}
#endif

__attribute__((noinline))
static void planar_to_pairs_signed(uint8_t *dst, const uint8_t *src, size_t bytes) {
#ifdef QT_INT4_X86
    if (__builtin_cpu_supports("avx2")) {
        if (bytes >= 64 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))
            qt_int4_avx512(dst, src, bytes);
        else qt_int4_avx2(dst, src, bytes);
        return;
    }
#endif
    qt_int4_scalar(dst, src, bytes);
}
#endif
