/* Copied into private candidate/qualification/; never a registered suite gate. */
#include "../deepseek_v4_internal.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const ColiDeepSeekV4Config *reference_engine_config(const ColiV4Engine *);
static unsigned checks;
#define CHECK(x) do { ++checks; if (!(x)) { \
    fprintf(stderr, "engine-config check failed line=%d\n", __LINE__); exit(1); } } while (0)

static const ColiDeepSeekV4Config *checked(ColiV4Engine *engine,
                                          unsigned char *snapshot, int reference) {
    if (engine) memcpy(snapshot, engine, sizeof(*engine));
    const ColiDeepSeekV4Config *result = reference ?
        reference_engine_config(engine) : coli_v4_engine_config(engine);
    if (engine) CHECK(memcmp(snapshot, engine, sizeof(*engine)) == 0);
    return result;
}

static void compare(ColiV4Engine *engine, unsigned char *snapshot) {
    const ColiDeepSeekV4Config *candidate = checked(engine, snapshot, 0);
    const ColiDeepSeekV4Config *reference = checked(engine, snapshot, 1);
    CHECK(candidate == reference);
    CHECK(candidate == &engine->config);
    CHECK(candidate->hidden_size == engine->config.hidden_size);
}

int main(void) {
    CHECK(sizeof(ColiV4Engine) <= 67108864u / 3);
    ColiV4Engine *a = malloc(sizeof(*a)), *b = malloc(sizeof(*b));
    unsigned char *snapshot = malloc(sizeof(*a));
    CHECK(a && b && snapshot);
    const int values[] = {0, 1, -1, 257, INT_MAX};
    const int patterns[] = {0, 0x5a, 0xa5, 0xff};
    for (size_t p = 0; p < sizeof(patterns)/sizeof(*patterns); ++p) {
        memset(a, patterns[p], sizeof(*a));
        memset(b, patterns[p], sizeof(*b));
        memcpy(snapshot, a, sizeof(*a));
        CHECK(checked(NULL, snapshot, 0) == NULL);
        CHECK(memcmp(snapshot, a, sizeof(*a)) == 0);
        CHECK(checked(NULL, snapshot, 1) == NULL);
        CHECK(memcmp(snapshot, a, sizeof(*a)) == 0);
        for (size_t v = 0; v < sizeof(values)/sizeof(*values); ++v) {
            a->config.hidden_size = values[v];
            b->config.hidden_size = values[(v + 1) % (sizeof(values)/sizeof(*values))];
            compare(a, snapshot);
            compare(b, snapshot);
            const ColiDeepSeekV4Config *stable = checked(a, snapshot, 0);
            CHECK(stable != checked(b, snapshot, 0));
            for (int repeat = 0; repeat < 3; ++repeat) compare(a, snapshot);
            CHECK(stable == &a->config);
            a->config.hidden_size = 42;
            CHECK(stable->hidden_size == 42);
            compare(a, snapshot);
        }
    }
    printf("{\"checks\":%u,\"matched\":true,\"engine_bytes\":%zu,"
           "\"fixture_heap_bytes\":%zu,\"GPU_calls\":0}\n",
           checks, sizeof(*a), 3 * sizeof(*a));
    free(snapshot);
    free(b);
    free(a);
    return 0;
}
