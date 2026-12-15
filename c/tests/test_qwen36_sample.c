/* The serve sampler (qwen36_sample.h) against a reference that sorts the whole vocabulary, as the sampler did
 * before: for the same logits and the same rand() values the same tokens, over many logit shapes, temperatures
 * and top_p values at Qwen3.6's vocabulary size; argmax at temperature 0; equal probabilities ordered by token id.
 * The reference sorts once per logits and temperature. Every case draws after its own srand(), with seeds spread
 * over the range of rand() so that the draws land anywhere in the nucleus, then four draws in a row from one
 * srand(), as the engine draws the tokens of a reply. */
#include "../qwen36_sample.h"
#include "sample_cand_ref.h"

static int ref_desc(const void *a, const void *b) {
    const SampleProb *x = a, *y = b;
    if (x->p != y->p) return (y->p > x->p) - (x->p > y->p);
    return (x->id > y->id) - (x->id < y->id);
}
static double ref_sort(SampleProb *rank, const float *lo, int V, float temp) {
    float mx = lo[0];
    for (int i = 1; i < V; i++) if (lo[i] > mx) mx = lo[i];
    double sum = 0;
    for (int i = 0; i < V; i++) { float p = expf((lo[i] - mx) / temp); sum += p; rank[i] = (SampleProb){p, i}; }
    qsort(rank, (size_t)V, sizeof(SampleProb), ref_desc);
    return sum;
}
static int ref_draw(const SampleProb *rank, double sum, int V, float top_p) {
    double cut = (top_p > 0.f && top_p < 1.f) ? top_p * sum : sum, kept = 0;
    int n = 0;
    while (n < V && kept < cut) kept += rank[n++].p;
    double r = ((double)rand() / RAND_MAX) * kept, acc = 0;
    int pick = rank[0].id;
    for (int i = 0; i < n; i++) { acc += rank[i].p; if (acc >= r) { pick = rank[i].id; break; } }
    return pick;
}

int main(void) {
    const int V = 248320;
    float *lo = malloc((size_t)V * sizeof(float));
    SampleProb *rank = malloc((size_t)V * sizeof(SampleProb));
    const float temps[] = {0.2f, 0.7f, 1.0f, 2.0f}, tops[] = {0.3f, 0.9f, 0.99f, 1.0f};
    int failures = 0, cases = 0;
    for (int trial = 0; trial < 13; trial++) {
        srand(500 + trial);
        for (int i = 0; i < V; i++) {               /* long tail plus a few peaks; trial 11 quantized: many ties */
            double u = (rand() + 0.5) / ((double)RAND_MAX + 1);
            lo[i] = (float)(-2.0 * log(-log(u)));
            if (trial == 11) lo[i] = floorf(lo[i] * 2.0f) * 0.5f;
        }
        if (trial == 12)                           /* the nucleus all ties: 50 tokens of exactly the same logit */
            for (int i = 0; i < 50; i++) lo[(i * 4967 + 13) % V] = 30.0f;
        else
            for (int i = 0; i < 25; i++) lo[rand() % V] += (float)((2 + trial) * (1.0 - i / 30.0) * 2.5);
        for (int a = 0; a < 4; a++) {
            double sum = ref_sort(rank, lo, V, temps[a]);
            for (int b = 0; b < 4; b++) {
                unsigned base = 9000u + (unsigned)(trial * 200 + a * 40 + b * 8);
                /* top_p 1 takes the full sort, the reference's own algorithm: one draw is enough there */
                int n = tops[b] < 1.f ? 6 : 1, want[10], got[10];
                for (int d = 0; d < n; d++) {
                    srand((base + d) * 2654435761u); want[d] = ref_draw(rank, sum, V, tops[b]);
                    srand((base + d) * 2654435761u); got[d] = serve_sample(lo, V, temps[a], tops[b]);
                }
                if (tops[b] < 1.f) {                /* four draws in a row from one srand(), as in a reply */
                    srand((base + 7) * 2654435761u); for (int k = 0; k < 4; k++) want[n + k] = ref_draw(rank, sum, V, tops[b]);
                    srand((base + 7) * 2654435761u); for (int k = 0; k < 4; k++) got[n + k] = serve_sample(lo, V, temps[a], tops[b]);
                    n += 4;
                }
                for (int d = 0; d < n; d++) {
                    cases++;
                    if (want[d] != got[d]) {
                        failures++;
                        if (failures <= 5) printf("FAIL trial %d T %.1f top_p %.2f draw %d: %d instead of %d\n", trial, temps[a], tops[b], d, got[d], want[d]);
                    }
                }
            }
        }
    }
    /* Q36_GPU_SAMPLE: the nucleus from the card's candidate list (the bucket rule with one bucket of margin more,
     * tests/sample_cand_ref.h) draws serve_sample's tokens for the same srand, over the same rows; a list the walk
     * cannot finish in (one candidate; no margin) says so (-1) instead of drawing */
    {
        SampleCand *cd = malloc((size_t)V * sizeof *cd);
        SampleProb *rk = malloc((size_t)V * sizeof *rk);
        int cand_cases = 0, cand_fail = 0, short_ok = 1, nomargin_short = 0, maxn = 0;
        for (int trial = 0; trial < 13; trial++) {
            srand(500 + trial);
            for (int i = 0; i < V; i++) {
                double u = (rand() + 0.5) / ((double)RAND_MAX + 1);
                lo[i] = (float)(-2.0 * log(-log(u)));
                if (trial == 11) lo[i] = floorf(lo[i] * 2.0f) * 0.5f;
            }
            if (trial == 12) for (int i = 0; i < 50; i++) lo[(i * 4967 + 13) % V] = 30.0f;
            else for (int i = 0; i < 25; i++) lo[rand() % V] += (float)((2 + trial) * (1.0 - i / 30.0) * 2.5);
            for (int a = 0; a < 4; a++) for (int b = 0; b < 3; b++) {
                float mx; double sum, kept = 0; int last, flags;
                int m = sample_cand_ref(lo, V, temps[a], tops[b], 2, V, cd, &mx, &sum, &last, &flags);
                if (m > maxn) maxn = m;
                int n = flags ? -1 : serve_nucleus_cand(cd, m, mx, sum, last, temps[a], tops[b], rk, &kept);
                for (int d = 0; d < 8; d++) {
                    unsigned seed = (7000u + (unsigned)(trial * 100 + a * 10 + b) * 8u + (unsigned)d) * 2654435761u;
                    srand(seed); int want = serve_sample(lo, V, temps[a], tops[b]);
                    srand(seed); int got = n < 0 ? -1 : serve_draw(rk, n, kept);
                    cand_cases++;
                    if (want != got) { cand_fail++; if (cand_fail <= 5) printf("FAIL cand trial %d T %.1f top_p %.2f draw %d: %d instead of %d (n %d)\n", trial, temps[a], tops[b], d, got, want, n); }
                }
                double k2;
                if (m > 1 && serve_nucleus_cand(cd, 1, mx, sum, last, temps[a], tops[b], rk, &k2) >= 0 && rk[0].p < tops[b] * sum) short_ok = 0;
                int m0 = sample_cand_ref(lo, V, temps[a], tops[b], 0, V, cd, &mx, &sum, &last, &flags);
                if (!flags && last < 255 && serve_nucleus_cand(cd, m0, mx, sum, last, temps[a], tops[b], rk, &k2) < 0) nomargin_short++;
            }
        }
        printf("card candidates: %d of %d draws as serve_sample (lists up to %d tokens); no margin refused %d lists\n",
               cand_cases - cand_fail, cand_cases, maxn, nomargin_short);
        if (cand_fail) failures += cand_fail;
        if (!short_ok) { failures++; printf("FAIL a one-candidate list short of the cut was not refused\n"); }
        if (!nomargin_short) { failures++; printf("FAIL a list without margin (the walk ends in its last bucket) was never refused\n"); }
        cases += cand_cases;
        free(cd); free(rk);
    }
    srand(1);
    int arg = 0;
    for (int i = 1; i < V; i++) if (lo[i] > lo[arg]) arg = i;
    if (serve_sample(lo, V, 0.f, 0.9f) != arg) { failures++; printf("FAIL temperature 0 is not the argmax\n"); }
    /* argmax_first against that scan: ties, NaNs (at 0 too), infinities, zeros of both signs, short vectors */
    unsigned rs = 7;
    for (int t = 0; t < 600; t++) {
        int n = t % 50 == 0 ? 1 + t % 37 : V;
        for (int i = 0; i < n; i++) { rs = rs * 1103515245u + 12345u; lo[i] = (float)((int)(rs >> 8) % 2000 - 1000) / 10.f; }
        int at = (int)((unsigned)t * 7919u % (unsigned)n);
        if (t % 6 == 1) lo[at] = NAN;
        if (t % 6 == 2) lo[0] = NAN;
        if (t % 6 == 3) lo[at] = INFINITY;
        if (t % 6 == 4) { lo[at] = 500.f; lo[(at + 17) % n] = 500.f; }
        if (t % 6 == 5) for (int i = 0; i < n; i++) lo[i] = i % 3 ? -0.0f : (i % 5 ? 0.0f : -1.0f);
        int want = 0;
        for (int i = 1; i < n; i++) if (lo[i] > lo[want]) want = i;
        if (argmax_first(lo, n) != want) { failures++; if (failures <= 5) printf("FAIL argmax_first case %d: %d instead of %d\n", t, argmax_first(lo, n), want); }
    }
    printf("serve sampler: %d of %d draws as the full sort%s\n", cases - (failures > 0 ? failures : 0), cases,
           failures ? "" : ", argmax at temperature 0");
    printf("%s\n", failures ? "FAILED" : "PASSED");
    free(rank);
    free(lo);
    return failures != 0;
}
