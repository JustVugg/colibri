#define main unused_merged_test_main
#include "test_deepseek_v4.c"
#undef main

int coli_v4_test_gpu_frequency_victim(const uint64_t *, const uint64_t *, int, uint64_t);
int coli_v4_test_gpu_ram_dedupe_ring(void);
int coli_v4_test_gpu_heat_decay(void);

int main(void) {
    uint64_t frequency[64], clock[64];
    for (int i = 0; i < 64; i++) {
        frequency[i] = 100;
        clock[i] = (uint64_t)(i + 1);
    }
    frequency[0] = 50000;
    frequency[12] = 1;
    clock[0] = 0;
    /* An old, heavily used expert survives a newer, rarely used one. */
    assert(coli_v4_test_gpu_frequency_victim(frequency, clock, 64, 100) == 12);
    frequency[12] = 100;
    frequency[4] = 2;
    frequency[5] = 2;
    assert(coli_v4_test_gpu_frequency_victim(frequency, clock, 64, 100) == 4);
    /* Never recycle a view just attached by the current forward. */
    frequency[63] = 0;
    clock[63] = 100;
    assert(coli_v4_test_gpu_frequency_victim(frequency, clock, 64, 100) == 4);
    for (int i = 0; i < 8; i++) {
        frequency[i] = 100;
        clock[i] = (uint64_t)(i + 1);
    }
    frequency[6] = 1;
    /* A nearly full eight-entry cache must retain the current layer's
     * newly attached views even if one has a very low frequency. */
    assert(coli_v4_test_gpu_frequency_victim(frequency, clock, 8, 10) == 0);

    /* Opt-in V4_GPU_HOT_CACHE=1: RAM dedupe bitmap (ram_first) + 16 transient ring slots. */
    assert(coli_v4_test_gpu_ram_dedupe_ring() == 0);
    /* V4_HEAT_DECAY mirror side: multi-period decay and UINT64_MAX pin guard. */
    assert(coli_v4_test_gpu_heat_decay() == 0);

    char directory[] = "colibri-v4-gpu-priority-XXXXXX", path[512], error[256];
    assert(mkdtemp(directory));
    snprintf(path, sizeof(path), "%s/model.safetensors", directory);
    assert(!write_fixture_experts(path, 8));
    setenv("COLI_V4_AUTOPIN", "0", 1);
    setenv("USAGE_SAVE", "0", 1);
    setenv("COLI_V4_PREWARM", "0", 1);
    setenv("COLI_V4_ROWS16", "0", 1);
    ColiDeepSeekV4ExpertStoreOptions options = {directory, 1, 8, 8 * 51, -1, UINT64_MAX, 0, 0};
    ColiExpertStore *store = NULL;
    assert(!coli_deepseek_v4_expert_store_open(&options, &store, error, sizeof(error)));
    ColiExpertKey key = {0, 3};
    assert(coli_v4_expert_store_frequency(store, key) == 0);
    coli_v4_expert_store_note_routed(store, key);
    coli_v4_expert_store_note_routed(store, key);
    assert(coli_v4_expert_store_frequency(store, key) == 2);
    ColiExpertStoreStats stats;
    store->ops->stats(store, &stats);
    assert(stats.requests == 0 && stats.misses == 0 && stats.bytes_read == 0);
    store->ops->destroy(store);
    /* V4_HEAT_DECAY=0.5,4 (Project Maya's lfu heat): live counts in 1/1024ths; a layer's counts
     * halve once per 4 credited routings of it, at the forward's tick, never between ticks. */
    setenv("V4_HEAT_DECAY", "0.5,4", 1);
    assert(!coli_deepseek_v4_expert_store_open(&options, &store, error, sizeof(error)));
    for (int i = 0; i < 3; i++) coli_v4_expert_store_note_routed(store, key);
    assert(coli_v4_expert_store_frequency(store, key) == 3 * 1024);
    coli_v4_heat_tick(store);   /* 3 routings < 4: no decay */
    assert(coli_v4_expert_store_frequency(store, key) == 3 * 1024);
    coli_v4_expert_store_note_routed(store, key);
    assert(coli_v4_expert_store_frequency(store, key) == 4 * 1024);
    coli_v4_heat_tick(store);
    assert(coli_v4_expert_store_frequency(store, key) == 2 * 1024);
    for (int i = 0; i < 8; i++) coli_v4_expert_store_note_routed(store, (ColiExpertKey){0, 5});
    coli_v4_heat_tick(store);   /* two periods: x0.25 */
    assert(coli_v4_expert_store_frequency(store, key) == 512);
    assert(coli_v4_expert_store_frequency(store, (ColiExpertKey){0, 5}) == 2 * 1024);
    store->ops->destroy(store);
    assert(coli_v4_heat_unit == 1);
    /* V4_HEAT_RAM=1 with V4_HEAT_DECAY: unpinned RAM slot with lowest decayed heat (oldest of
     * equals) is evicted ahead of an older, hotter slot (6 RAM slots, 8 experts, 0 pins). */
    setenv("V4_HEAT_DECAY", "0.9,100", 1);
    setenv("V4_HEAT_RAM", "1", 1);
    ColiDeepSeekV4ExpertStoreOptions small = {directory, 1, 8, 6 * 51, 0, UINT64_MAX, 0, 0};
    assert(!coli_deepseek_v4_expert_store_open(&small, &store, error, sizeof(error)));
    for (int e = 0; e < 6; e++) {
        ColiExpertView v;
        assert(!coli_expert_lookup(store, (ColiExpertKey){0, e}, &v));
        coli_expert_release(store, &v);
    }
    /* Boost heat of 0, 1, 2, 4; leave 3 (older) and 5 (newer) tied at 1*1024. */
    for (int e = 0; e < 5; e++) {
        if (e == 3) continue;
        for (int r = 0; r < 4; r++) coli_v4_expert_store_note_routed(store, (ColiExpertKey){0, e});
    }
    /* Loading expert 6 must evict expert 3 (lowest heat, oldest of equals), keeping 0 and 5. */
    ColiExpertView v6;
    assert(!coli_expert_lookup(store, (ColiExpertKey){0, 6}, &v6));
    coli_expert_release(store, &v6);
    assert(coli_v4_expert_store_resident(store, (ColiExpertKey){0, 0}) == 1);
    assert(coli_v4_expert_store_resident(store, (ColiExpertKey){0, 3}) == 0);
    assert(coli_v4_expert_store_resident(store, (ColiExpertKey){0, 5}) == 1);
    assert(coli_v4_expert_store_resident(store, (ColiExpertKey){0, 6}) == 1);
    store->ops->destroy(store);
    assert(coli_v4_heat_unit == 1);
    unsetenv("V4_HEAT_RAM");
    unsetenv("V4_HEAT_DECAY");
    assert(!scratch_remove(directory, path));
    puts("v4 GPU priority: frequency beats recency, live views protected, RAM dedupe + 16 transient ring slots, CUDA history counted without RAM reads: ok");
    return 0;
}
