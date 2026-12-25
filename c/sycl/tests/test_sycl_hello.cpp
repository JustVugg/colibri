/* test_sycl_hello.cpp -- the first kernel on each card: the Level Zero check `coli setup` ends a
 * SYCL setup with, and `coli doctor --gpu` runs (setup_sycl.py, level_zero_checks). The cards are
 * opened through the backend (coli_sycl_open: the engine's ordinals, from --device N[,M..] or
 * COLI_GPUS, as the other GPU tests take them); on each, 16 MiB of words go to the card, one kernel
 * mixes every word with integer arithmetic, the words come back and are compared bit for bit with
 * the same arithmetic on the host. One line a card:
 *
 *   [SYCL] hello: device 1, Intel(R) Arc(TM) Pro B60 Graphics, 0000:46:00.0: 4194304 words copied
 *   to the card, computed and copied back, bit-exact
 *
 * and exit 0; a card whose words differ, or whose queue throws, prints "[SYCL] hello: FAIL device N"
 * with the reason, exit 1; a list that cannot be opened, exit 3. It links the profile units alone
 * (as coli-sycl-list), not the backend, so it builds in seconds beside every SYCL engine. */
#include "../coli_sycl.h"
#include "sycl_test_args.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

/* the backend's per-device table (coli_sycl_open refuses ordinals past it) */
static const int MAX_CARDS = 16;

/* every bit of the result depends on every bit of the word and of its index (a murmur finalizer):
 * a word copied to the wrong place, a lane that computed nothing, a short copy all show */
static inline uint32_t mix(uint32_t v, uint32_t i) {
    v ^= i * 0x9E3779B9u;
    v *= 0x85EBCA6Bu;
    v ^= v >> 13;
    v *= 0xC2B2AE35u;
    return v ^ (v >> 16);
}

int main(int argc, char **argv) {
    int devices[MAX_CARDS];
    const int n = sycl_test_devices(argc, argv, devices, MAX_CARDS);
    if (n < 0) return 0;   /* --list printed */
    if (!coli_sycl_open(devices, n)) {
        std::printf("[SYCL] hello: FAIL the cards could not be opened (the lines above say why)\n");
        return 3;
    }
    const size_t words = (size_t)4 << 20;
    std::vector<uint32_t> in(words), out(words);
    uint32_t s = 12345u;
    for (size_t i = 0; i < words; i++) { s = s * 1664525u + 1013904223u; in[i] = s; }
    int fails = 0;
    for (int k = 0; k < n; k++) {
        const int d = devices[k];
        const coli_sycl_profile &p = coli_sycl_profile_for(d);
        sycl::queue &q = coli_sycl_queue(d);
        uint32_t *x = nullptr;
        try {
            x = sycl::malloc_device<uint32_t>(words, q);
            if (!x) {
                std::printf("[SYCL] hello: FAIL device %d, %s: no device memory for %zu words\n", d, p.device_name, words);
                fails++;
                continue;
            }
            std::fill(out.begin(), out.end(), 0u);
            q.memcpy(x, in.data(), words * sizeof(uint32_t)).wait_and_throw();
            q.parallel_for(sycl::range<1>(words), [=](sycl::id<1> id) {
                const uint32_t i = (uint32_t)id[0];
                x[i] = mix(x[i], i);
            }).wait_and_throw();
            q.memcpy(out.data(), x, words * sizeof(uint32_t)).wait_and_throw();
            sycl::free(x, q);
            x = nullptr;
        } catch (const sycl::exception &e) {
            std::printf("[SYCL] hello: FAIL device %d, %s: %s\n", d, p.device_name, e.what());
            if (x) sycl::free(x, q);
            fails++;
            continue;
        }
        size_t bad = 0, first = 0;
        for (size_t i = 0; i < words; i++)
            if (out[i] != mix(in[i], (uint32_t)i)) { if (!bad) first = i; bad++; }
        if (bad) {
            std::printf("[SYCL] hello: FAIL device %d, %s, %s: %zu of %zu words differ from the host "
                        "(the first at %zu: %08x, the host's %08x)\n", d, p.device_name, p.pci_address, bad, words,
                        first, out[first], mix(in[first], (uint32_t)first));
            fails++;
        } else {
            std::printf("[SYCL] hello: device %d, %s, %s: %zu words copied to the card, computed and copied back, "
                        "bit-exact\n", d, p.device_name, p.pci_address, words);
        }
    }
    coli_sycl_close();
    return fails ? 1 : 0;
}
