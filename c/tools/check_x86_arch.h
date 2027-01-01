/* Preprocess only. No target binary is executed during detection.
 * Missing feature macros select a lower baseline, never a higher one. */
#if defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_16) && defined(__LAHF_SAHF__) && \
    defined(__POPCNT__) && defined(__SSE3__) && defined(__SSSE3__) && \
    defined(__SSE4_1__) && defined(__SSE4_2__)
# if defined(__AVX__) && defined(__AVX2__) && defined(__BMI__) && \
     defined(__BMI2__) && defined(__F16C__) && defined(__FMA__) && \
     defined(__LZCNT__) && defined(__MOVBE__) && defined(__XSAVE__)
x86-64-v3
# else
x86-64-v2
# endif
#else
x86-64
#endif
