/* The sorted prefix and seeded draws agree with the original full sort. */
#define main inkling_main_unused
#include "../inkling.c"
#undef main

static int reference_sample(const float *logits, int size, float top_p, PI *rank) {
    int best = 0;
    for (int i = 1; i < size; i++) if (logits[i] > logits[best]) best = i;
    double sum = 0;
    for (int i = 0; i < size; i++) {
        rank[i] = (PI){expf(logits[i] - logits[best]), i};
        sum += rank[i].p;
    }
    qsort(rank, (size_t)size, sizeof(PI), pi_desc);
    const double cut = (top_p > 0.f && top_p < 1.f) ? top_p * sum : sum;
    double mass = 0;
    int kept = 0;
    while (kept < size && mass < cut) mass += rank[kept++].p;
    const double draw = rng_next() * mass;
    double running = 0;
    for (int i = 0; i < kept; i++) {
        running += rank[i].p;
        if (running >= draw) return rank[i].i;
    }
    return rank[0].i;
}

int main(void) {
    enum { SIZE = 8192 };
    enum { SHARP, FLAT, TIED, TAIL_REQUIRED };
    float logits[SIZE];
    PI rank[SIZE];
    const float cuts[] = {0.0f, 0.35f, 0.9f, 0.999f, 1.0f};
    int draws = 0;
    for (int shape = SHARP; shape <= TAIL_REQUIRED; shape++) {
        const float tail = shape == TAIL_REQUIRED ? 2.f + logf(9e-7f) : -42.f;
        for (int i = 0; i < SIZE; i++)
            logits[i] = shape == FLAT ? (float)(i % 50) / 40.f : tail;
        if (shape == SHARP)
            for (int i = 0; i < 40; i++) logits[13 + 113 * i] = -i / 19.f;
        else if (shape != FLAT)
            logits[13] = logits[29] = 2.f;

        for (size_t p = 0; p < sizeof(cuts) / sizeof(cuts[0]); p++) {
            for (uint64_t seed = 1; seed <= 16; seed++) {
                const uint64_t initial = seed * 0x9E3779B97F4A7C15ull;
                g_rng = initial;
                const int expected = reference_sample(logits, SIZE, cuts[p], rank);
                g_rng = initial;
                const int actual = sample_logits(logits, SIZE, 1.f, cuts[p]);
                if (actual != expected) {
                    fprintf(stderr, "shape %d cutoff %.3f selected %d instead of %d\n",
                            shape, cuts[p], actual, expected);
                    return 1;
                }
                draws++;
            }
        }
    }
    if (sample_logits(logits, SIZE, 0.f, 0.9f) != 13) return 1;
    printf("Inkling sampler matched %d seeded full-sort draws and greedy selection\n", draws);
    return 0;
}
