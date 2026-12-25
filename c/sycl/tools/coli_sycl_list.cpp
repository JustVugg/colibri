/* coli-sycl-list: the GPUs the SYCL backend would use, without an engine or a model.
 *
 *   coli-sycl-list          every GPU's profile, COLI_SYCL_LIST=1's text
 *   coli-sycl-list --json   one JSON object, {"devices": [...]}: the ordinals (COLI_GPUS / --gpu),
 *                           names, PCI addresses and ids, total and free bytes
 *
 * The launcher's planner reads the JSON form (resource_plan.py, as it reads nvidia-smi for
 * NVIDIA cards), so `coli plan`, `coli tune` and `coli bench` see the cards the engine sees,
 * in the engine's order. No device is opened and no kernel runs. Exit 0 with an empty list
 * when the runtime finds no GPU; 2 on a wrong argument. */
#include <cstdio>
#include <cstring>

#include "coli_sycl.h"

int main(int argc, char **argv) {
    bool json = argc == 2 && !strcmp(argv[1], "--json");
    if (argc > 1 && !json) {
        std::fprintf(stderr, "usage: %s [--json]\n", argv[0]);
        return 2;
    }
    if (json) coli_sycl_print_devices_json();
    else coli_sycl_print_profiles();
    return 0;
}
