/* The host's twin of cuda_chain.cu's sample_rows (Q36_GPU_SAMPLE) for the tests: the row's max, the
 * double sum of every p = expf((v - mx) / temp) in token order, serve_sample's exponent buckets, the
 * last bucket where their running total reaches top_p of the sum plus `margin` (the card's 2, the CPU
 * sampler's 1), and every token in those buckets as (id, raw logit), at most cap of them.
 * Returns the tokens listed; *flags as the card's: bit0 more than cap, bit1 the max or the sum not finite. */
#ifndef SAMPLE_CAND_REF_H
#define SAMPLE_CAND_REF_H
#include "../qwen36_sample.h"

static inline int sample_cand_ref(const float *lo, int V, float temp, float top_p, int margin, int cap, SampleCand *cd,
                                  float *mx_out, double *sum_out, int *last_out, int *flags) {
    float mx = lo[0];
    for (int i = 1; i < V; i++) if (lo[i] > mx) mx = lo[i];
    double sum = 0.0, bucket[256] = {0};
    for (int i = 0; i < V; i++) {
        float p = expf((lo[i] - mx) / temp); uint32_t b; memcpy(&b, &p, 4);
        sum += p; bucket[255 - ((b >> 23) & 255)] += p;
    }
    const double cut = (double)top_p * sum;
    int last = 0; double total = 0.0;
    while (last < 256) { total += bucket[last]; if (total >= cut) break; last++; }
    last = last + margin > 255 ? 255 : last + margin;
    *mx_out = mx; *sum_out = sum; *last_out = last;
    *flags = (!isfinite(sum) || !(sum > 0.0) || !isfinite(mx)) ? 2 : 0;
    if (*flags) return 0;
    int n = 0;
    for (int i = 0; i < V; i++) {
        float p = expf((lo[i] - mx) / temp); uint32_t b; memcpy(&b, &p, 4);
        if (255 - (int)((b >> 23) & 255) > last) continue;
        if (n < cap) { cd[n].id = i; cd[n].lg = lo[i]; }
        n++;
    }
    if (n > cap) { *flags |= 1; n = cap; }
    return n;
}
#endif
