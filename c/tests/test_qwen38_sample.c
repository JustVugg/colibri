/* The qwen38 serve sampler (qwen38_sample.h) against a reference that sorts the whole vocabulary: for the
 * same logits and the same rand() values the same tokens, over many logit shapes, temperatures, top_p values
 * and top-k values (none, 1, 20, 64, the whole vocabulary) at Qwen4's vocabulary size. With top-k the
 * reference keeps the k most probable tokens and applies top_p to their mass, as Hugging Face's and
 * llama.cpp's samplers do; with neither top-k nor a nucleus it walks the vocabulary in id order, as the
 * engine did before. Also: argmax at temperature 0, and COLI_TOP_K's parsing. */
#include "../qwen38_sample.h"

static double ref_sort(SampleProb *rank, float *prob, const float *lo, int V, float temp) {
    float mx = lo[0];
    for (int i = 1; i < V; i++) if (lo[i] > mx) mx = lo[i];
    double sum = 0;
    for (int i = 0; i < V; i++) { float p = expf((lo[i] - mx) / temp); sum += p; prob[i] = p; rank[i] = (SampleProb){p, i}; }
    qsort(rank, (size_t)V, sizeof(SampleProb), sample_prob_desc);
    return sum;
}
static int ref_draw(const SampleProb *rank, const float *prob, double sum, int V, float top_p, int top_k) {
    const int k = top_k > 0 && top_k < V ? top_k : 0, nucleus = top_p > 0.f && top_p < 1.f;
    if (!k && !nucleus) {                              /* no nucleus: the vocabulary in id order */
        double r = ((double)rand() / RAND_MAX) * sum, acc = 0;
        for (int i = 0; i < V; i++) { acc += prob[i]; if (acc >= r) return i; }
        return V - 1;
    }
    const int nk = k ? k : V;
    double mass = 0;
    if (k) for (int i = 0; i < nk; i++) mass += rank[i].p;
    else mass = sum;
    const double cut = nucleus ? top_p * mass : mass;
    double kept = 0; int n = 0;
    while (n < nk && kept < cut) kept += rank[n++].p;
    double r = ((double)rand() / RAND_MAX) * kept, acc = 0;
    int pick = rank[0].id;
    for (int i = 0; i < n; i++) { acc += rank[i].p; if (acc >= r) { pick = rank[i].id; break; } }
    return pick;
}

int main(void) {
    const int V = 248320;
    float *lo = malloc((size_t)V * sizeof(float)), *prob = malloc((size_t)V * sizeof(float));
    SampleProb *rank = malloc((size_t)V * sizeof(SampleProb));
    const float temps[] = {0.7f, 1.0f, 2.0f}, tops[] = {0.3f, 0.9f, 0.95f, 1.0f};
    const int ks[] = {0, 1, 20, 64, V};
    int failures = 0, cases = 0, distinct_k = 0;
    for (int trial = 0; trial < 8; trial++) {
        srand(700 + trial);
        for (int i = 0; i < V; i++) {               /* long tail plus a few peaks; trial 6 quantized: many ties */
            double u = (rand() + 0.5) / ((double)RAND_MAX + 1);
            lo[i] = (float)(-2.0 * log(-log(u)));
            if (trial == 6) lo[i] = floorf(lo[i] * 2.0f) * 0.5f;
        }
        if (trial == 7)                             /* the head all ties: 50 tokens of exactly the same logit */
            for (int i = 0; i < 50; i++) lo[(i * 4967 + 13) % V] = 30.0f;
        else
            for (int i = 0; i < 25; i++) lo[rand() % V] += (float)((2 + trial) * (1.0 - i / 30.0) * 2.5);
        for (int a = 0; a < 3; a++) {
            double sum = ref_sort(rank, prob, lo, V, temps[a]);
            for (int b = 0; b < 4; b++)
                for (int c = 0; c < 5; c++) {
                    unsigned base = 5000u + (unsigned)(trial * 600 + a * 120 + b * 24 + c * 4);
                    int want[8], got[8], n = 4;
                    for (int d = 0; d < n; d++) {
                        srand((base + d) * 2654435761u); want[d] = ref_draw(rank, prob, sum, V, tops[b], ks[c]);
                        srand((base + d) * 2654435761u); got[d] = serve_sample_k(lo, V, temps[a], tops[b], ks[c]);
                    }
                    /* four draws in a row from one srand(), as in a reply */
                    srand(base * 40503u + 11u); for (int d = 0; d < 4; d++) want[n + d] = ref_draw(rank, prob, sum, V, tops[b], ks[c]);
                    srand(base * 40503u + 11u); for (int d = 0; d < 4; d++) got[n + d] = serve_sample_k(lo, V, temps[a], tops[b], ks[c]);
                    n += 4;
                    for (int d = 0; d < n; d++) {
                        cases++;
                        if (want[d] != got[d]) {
                            failures++;
                            if (failures <= 5) printf("FAIL trial %d T %.1f top_p %.2f top_k %d draw %d: %d instead of %d\n",
                                                      trial, temps[a], tops[b], ks[c], d, got[d], want[d]);
                        }
                    }
                }
            /* top-k 1 is the argmax whatever the nucleus; top-k 20 never leaves the 20 most probable */
            for (int d = 0; d < 20; d++) {
                srand(31u + (unsigned)d);
                if (serve_sample_k(lo, V, temps[a], 1.0f, 1) != rank[0].id) { failures++; printf("FAIL top_k 1 is not the argmax\n"); }
                srand(91u + (unsigned)d);
                int t = serve_sample_k(lo, V, temps[a], 1.0f, 20), in = 0;
                for (int i = 0; i < 20; i++) in |= rank[i].id == t;
                if (!in) { failures++; printf("FAIL top_k 20 drew a token outside the 20 most probable\n"); }
            }
        }
        /* the setting changes the draws: top-k 20 and none differ somewhere at temperature 2 */
        for (int d = 0; d < 40 && !distinct_k; d++) {
            srand(4000u + (unsigned)d); int none = serve_sample_k(lo, V, 2.0f, 1.0f, 0);
            srand(4000u + (unsigned)d); int twenty = serve_sample_k(lo, V, 2.0f, 1.0f, 20);
            distinct_k = none != twenty;
        }
    }
    if (!distinct_k) { failures++; printf("FAIL top_k 20 never changed a draw at temperature 2\n"); }
    /* COLI_TOP_K: read once; a negative or non-numeric value is no top-k */
#ifdef _WIN32
    _putenv("COLI_TOP_K=junk");
#else
    setenv("COLI_TOP_K", "junk", 1);
#endif
    if (serve_top_k() != 0) { failures++; printf("FAIL COLI_TOP_K=junk is not 0\n"); }
    srand(1);
    int arg = 0;
    for (int i = 1; i < V; i++) if (lo[i] > lo[arg]) arg = i;
    /* serve_sample (the engine's call, COLI_TOP_K from the environment) at temperature 0 */
    if (serve_sample(lo, V, 0.f, 0.9f) != arg) { failures++; printf("FAIL temperature 0 is not the argmax\n"); }
    printf("qwen38 serve sampler: %d of %d draws as the full sort, top-k 1 the argmax, top-k 20 within the 20 most probable\n",
           cases - failures, cases);
    printf("%s\n", failures ? "FAILED" : "PASSED");
    free(rank); free(prob); free(lo);
    return failures != 0;
}
