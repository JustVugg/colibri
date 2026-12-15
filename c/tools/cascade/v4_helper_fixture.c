/* Private deterministic helper qualification; no model or backend calls. */
#include "deepseek_v4_internal.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void *reference_layer_gpu(const ColiDeepSeekV4LayerWeights *, const char *);
int reference_layer_gpu_set(ColiDeepSeekV4LayerWeights *, const char *, void *);

static unsigned checks;
static int handles[64];
#define CHECK(x) do { checks++; if (!(x)) { \
    fprintf(stderr, "helper check failed line=%d\n", __LINE__); exit(1); } } while (0)

static void compare(ColiDeepSeekV4LayerWeights *a, ColiDeepSeekV4LayerWeights *b,
                    const char *suffix, void *handle, int null_weights) {
    ColiDeepSeekV4LayerWeights *ca = null_weights ? NULL : a;
    ColiDeepSeekV4LayerWeights *cb = null_weights ? NULL : b;
    CHECK(coli_v4_layer_gpu(ca, suffix) == reference_layer_gpu(cb, suffix));
    CHECK(memcmp(a->gpu, b->gpu, sizeof(a->gpu)) == 0);
    CHECK(coli_v4_layer_gpu_set(ca, suffix, handle) ==
          reference_layer_gpu_set(cb, suffix, handle));
    CHECK(memcmp(a->gpu, b->gpu, sizeof(a->gpu)) == 0);
    CHECK(coli_v4_layer_gpu(ca, suffix) == reference_layer_gpu(cb, suffix));
    CHECK(memcmp(a, b, sizeof(*a)) == 0); /* includes all non-target sentinels */
}

int main(void) {
    const int layers[] = {-1, 0, 1, 17, 1024, INT_MAX};
    const size_t counts[] = {0, 1, 3, 7, COLI_V4_MAX_LAYER_TENSORS};
    const char *queries[] = {NULL, "", "query", "bare", "missing", "duplicate"};
    ColiDeepSeekV4LayerWeights a, b;
    for (size_t l = 0; l < sizeof(layers)/sizeof(*layers); ++l)
    for (size_t n = 0; n < sizeof(counts)/sizeof(*counts); ++n)
    for (int mode = 0; mode < 4; ++mode) {
        memset(&a, 0, sizeof(a));
        a.plan.layer = layers[l];
        a.plan.tensor_count = counts[n];
        for (size_t i = 0; i < COLI_V4_MAX_LAYER_TENSORS; ++i) {
            snprintf(a.plan.tensors[i].name, sizeof(a.plan.tensors[i].name),
                     "layers.%d.sentinel%zu.weight", a.plan.layer, i);
            a.gpu[i] = &handles[i];
            a.data[i] = &handles[63];
        }
        if (a.plan.tensor_count) {
            size_t at = mode == 0 ? 0 : mode == 1 ? a.plan.tensor_count / 2 :
                        a.plan.tensor_count - 1;
            snprintf(a.plan.tensors[at].name, sizeof(a.plan.tensors[at].name),
                     "layers.%d.query%s", a.plan.layer, mode == 3 ? "" : ".weight");
            if (a.plan.tensor_count >= 3) {
                snprintf(a.plan.tensors[0].name, sizeof(a.plan.tensors[0].name),
                         "layers.%d.duplicate.weight", a.plan.layer);
                snprintf(a.plan.tensors[1].name, sizeof(a.plan.tensors[1].name),
                         "layers.%d.duplicate.weight", a.plan.layer);
                snprintf(a.plan.tensors[2].name, sizeof(a.plan.tensors[2].name),
                         "layers.%d.bare", a.plan.layer);
            }
        }
        b = a;
        for (size_t q = 0; q < sizeof(queries)/sizeof(*queries); ++q) {
            compare(&a, &b, queries[q], &handles[61], 0);
            compare(&a, &b, queries[q], NULL, 0);
            compare(&a, &b, queries[q], &handles[62], 1);
        }
    }
    /* Independent explicit precedence/first-match oracle, not just reference equality. */
    memset(&a, 0, sizeof(a));
    a.plan.layer = 3;
    a.plan.tensor_count = 3;
    strcpy(a.plan.tensors[0].name, "layers.3.target");
    strcpy(a.plan.tensors[1].name, "layers.3.target.weight");
    strcpy(a.plan.tensors[2].name, "layers.3.target.weight");
    a.gpu[0] = &handles[0]; a.gpu[1] = &handles[1]; a.gpu[2] = &handles[2];
    CHECK(coli_v4_layer_gpu(&a, "target") == &handles[1]);
    CHECK(coli_v4_layer_gpu_set(&a, "target", NULL) == 0);
    CHECK(a.gpu[0] == &handles[0] && a.gpu[1] == NULL && a.gpu[2] == &handles[2]);
    CHECK(coli_v4_layer_gpu(&a, "target") == NULL);
    CHECK(coli_v4_layer_gpu_set(&a, "absent", &handles[4]) == -1);
    CHECK(coli_v4_layer_gpu(NULL, "target") == NULL);
    CHECK(coli_v4_layer_gpu_set(NULL, "target", &handles[4]) == -1);
    printf("{\"checks\":%u,\"matched\":true,\"GPU_calls\":0}\n", checks);
    return 0;
}
