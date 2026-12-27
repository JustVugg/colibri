#ifndef QWEN36_CUDA_PROFILE_H
#define QWEN36_CUDA_PROFILE_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    Q36_GPU_NONE = 0,
    Q36_GPU_5090 = 1,
    Q36_GPU_PRO6000 = 2,
    Q36_GPU_4090 = 3,
    Q36_GPU_L40S = 4,
    Q36_GPU_L4,
    Q36_GPU_A100,
    Q36_GPU_3090,
    Q36_GPU_PRO4000,
    Q36_GPU_HOPPER,
    Q36_GPU_AMPERE,
    Q36_GPU_TURING,
    Q36_GPU_TURING_GTX,
    Q36_GPU_VOLTA,
    Q36_GPU_PASCAL,
    /* Intel Xe2 discrete GPUs (Battlemage: the Arc B-series, Arc Pro B60 and B70), the SYCL build's
     * chain table (sycl/chain_sycl.cpp) keys it on the device's architecture, not its name */
    Q36_GPU_BATTLEMAGE,
};

enum {
    Q36_PROMPT_CACHE = 1u << 0,
    Q36_EXPERT_ROUTE = 1u << 1,
    Q36_FLASH_ATTN = 1u << 2,
    Q36_ASYNC_COPIES = 1u << 3,
    Q36_SHORT_MATMUL = 1u << 4,
    Q36_TILED_MATMUL = 1u << 5,
    Q36_ACTIVATION_CACHE = 1u << 6,
    Q36_SHARED_SWIGLU = 1u << 7,
    Q36_FUSED_NORM = 1u << 8,
    Q36_DNCONV = 1u << 9,
    Q36_DNREC = 1u << 10,
    Q36_EXPERT_MATMUL = 1u << 11,
    Q36_LONG_ATTN = 1u << 12,
};
#define Q36_ALL_FEATURES ((1u << 13) - 1u)
#define Q36_AVAILABLE_FEATURES ((1u << 13) - 1u)

#define Q36_PRO4000_NAME "NVIDIA RTX PRO 4000 Blackwell"

/* Match the complete device name and compute capability for each profile. */
static inline int q36_cuda_device_profile(int major, int minor, const char *name,
                                          size_t total_global_mem) {
    static const struct {
        int profile, major, minor;
        const char *name, *alias;
        uint64_t min_memory, max_memory;
    } devices[] = {
        /* Blackwell (sm_120 / sm_121 / sm_100 / sm_103) */
        {Q36_GPU_5090, 12, 0, "NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 5090 D", 0, 0},
        {Q36_GPU_5090, 12, 0, "NVIDIA GeForce RTX 5090 D v2", NULL, 0, 0},
        {Q36_GPU_PRO6000, 12, 0, "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 0, 0},
        {Q36_GPU_PRO6000, 12, 0, "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", NULL, 0, 0},
        {Q36_GPU_PRO4000, 12, 0, "NVIDIA RTX PRO 5000 Blackwell", "NVIDIA RTX PRO 4500 Blackwell", 0, 0},
        {Q36_GPU_PRO4000, 12, 0, Q36_PRO4000_NAME, "NVIDIA RTX PRO 4000 Blackwell SFF Edition", 0, 0},
        {Q36_GPU_PRO4000, 12, 0, "NVIDIA RTX PRO 2000 Blackwell", NULL, 0, 0},
        {Q36_GPU_PRO4000, 12, 0, "NVIDIA GeForce RTX 5090 Laptop GPU", NULL, 0, 0},
        {Q36_GPU_PRO4000, 12, 0, "NVIDIA GeForce RTX 5080", "NVIDIA GeForce RTX 5080 Laptop GPU", 0, 0},
        {Q36_GPU_PRO4000, 12, 0, "NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5070 Ti Laptop GPU", 0, 0},
        {Q36_GPU_PRO4000, 12, 0, "NVIDIA GeForce RTX 5070", "NVIDIA GeForce RTX 5070 Laptop GPU", 0, 0},
        {Q36_GPU_PRO4000, 12, 0, "NVIDIA GeForce RTX 5060 Ti", NULL, 0, 0},
        {Q36_GPU_PRO4000, 12, 0, "NVIDIA GeForce RTX 5060", "NVIDIA GeForce RTX 5060 Laptop GPU", 0, 0},
        {Q36_GPU_PRO4000, 12, 0, "NVIDIA GeForce RTX 5050", "NVIDIA GeForce RTX 5050 Laptop GPU", 0, 0},
        {Q36_GPU_PRO4000, 12, 1, "NVIDIA GB10", NULL, 0, 0},
        {Q36_GPU_HOPPER, 10, 0, "NVIDIA B200", "NVIDIA B100", 0, 0},
        {Q36_GPU_HOPPER, 10, 0, "NVIDIA GB200", NULL, 0, 0},
        {Q36_GPU_HOPPER, 10, 3, "NVIDIA B300", NULL, 0, 0},

        /* Hopper (sm_90) */
        {Q36_GPU_HOPPER, 9, 0, "NVIDIA H100 80GB HBM3", "NVIDIA H100 SXM5 80GB", 0, 0},
        {Q36_GPU_HOPPER, 9, 0, "NVIDIA H100 PCIe", "NVIDIA H100 NVL", 0, 0},
        {Q36_GPU_HOPPER, 9, 0, "NVIDIA H200", "NVIDIA H200 NVL", 0, 0},
        {Q36_GPU_HOPPER, 9, 0, "NVIDIA H20", NULL, 0, 0},
        {Q36_GPU_HOPPER, 9, 0, "NVIDIA GH200 480GB", "NVIDIA GH200 120GB", 0, 0},

        /* Ada Lovelace (sm_89) */
        {Q36_GPU_4090, 8, 9, "NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 4090 D", 0, 0},
        {Q36_GPU_L40S, 8, 9, "NVIDIA L40S", "NVIDIA L40", 0, 0},
        {Q36_GPU_L40S, 8, 9, "NVIDIA RTX 6000 Ada Generation", "NVIDIA RTX 5880 Ada Generation", 0, 0},
        {Q36_GPU_L40S, 8, 9, "NVIDIA RTX 5000 Ada Generation", NULL, 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA L4", "L4", 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA L20", "NVIDIA L2", 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA RTX 4500 Ada Generation", "NVIDIA RTX 4000 Ada Generation", 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA RTX 4000 SFF Ada Generation", "NVIDIA RTX 3500 Ada Generation Laptop GPU", 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA RTX 3000 Ada Generation Laptop GPU", "NVIDIA RTX 2000 Ada Generation", 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA GeForce RTX 4090 Laptop GPU", NULL, 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA GeForce RTX 4080", 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA GeForce RTX 4080 Laptop GPU", NULL, 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA GeForce RTX 4070 Ti SUPER", "NVIDIA GeForce RTX 4070 Ti", 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA GeForce RTX 4070 SUPER", "NVIDIA GeForce RTX 4070", 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA GeForce RTX 4070 Laptop GPU", NULL, 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA GeForce RTX 4060 Ti", "NVIDIA GeForce RTX 4060", 0, 0},
        {Q36_GPU_L4, 8, 9, "NVIDIA GeForce RTX 4060 Laptop GPU", "NVIDIA GeForce RTX 4050 Laptop GPU", 0, 0},

        /* Ampere (sm_80 / sm_86 / sm_87) */
        {Q36_GPU_A100, 8, 0, "NVIDIA A100-SXM4-40GB", "NVIDIA A100-PCIE-40GB", UINT64_C(38) << 30, UINT64_C(42) << 30},
        {Q36_GPU_A100, 8, 0, "NVIDIA A100-SXM4-80GB", "NVIDIA A100-PCIE-80GB", UINT64_C(76) << 30, UINT64_C(84) << 30},
        {Q36_GPU_A100, 8, 0, "NVIDIA A100 80GB PCIe", NULL, 0, 0},
        {Q36_GPU_A100, 8, 0, "NVIDIA A800-SXM4-80GB", "NVIDIA A800 80GB PCIe", 0, 0},
        {Q36_GPU_A100, 8, 0, "NVIDIA A30", NULL, 0, 0},
        {Q36_GPU_3090, 8, 6, "NVIDIA GeForce RTX 3090", NULL, 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA GeForce RTX 3090 Ti", NULL, 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA GeForce RTX 3080 Ti", "NVIDIA GeForce RTX 3080 Ti Laptop GPU", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA GeForce RTX 3080", "NVIDIA GeForce RTX 3080 Laptop GPU", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA GeForce RTX 3070 Ti", "NVIDIA GeForce RTX 3070 Ti Laptop GPU", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA GeForce RTX 3070", "NVIDIA GeForce RTX 3070 Laptop GPU", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA GeForce RTX 3060 Ti", "NVIDIA GeForce RTX 3060", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA GeForce RTX 3060 Laptop GPU", "NVIDIA GeForce RTX 3050 Ti Laptop GPU", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA GeForce RTX 3050", "NVIDIA GeForce RTX 3050 6GB", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA GeForce RTX 3050 Laptop GPU", NULL, 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA A40", "NVIDIA A10", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA A10G", "NVIDIA A16", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA A2", NULL, 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA RTX A6000", "NVIDIA RTX A5500", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA RTX A5000", "NVIDIA RTX A4500", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA RTX A4000", "NVIDIA RTX A3000 Laptop GPU", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA RTX A2000", "NVIDIA RTX A2000 12GB", 0, 0},
        {Q36_GPU_AMPERE, 8, 6, "NVIDIA RTX A1000", "NVIDIA RTX A500 Laptop GPU", 0, 0},
        {Q36_GPU_AMPERE, 8, 7, "Orin", NULL, 0, 0},

        /* Turing with Tensor Cores (sm_75) */
        {Q36_GPU_TURING, 7, 5, "NVIDIA TITAN RTX", "TITAN RTX", 0, 0},
        {Q36_GPU_TURING, 7, 5, "NVIDIA GeForce RTX 2080 Ti", "GeForce RTX 2080 Ti", 0, 0},
        {Q36_GPU_TURING, 7, 5, "NVIDIA GeForce RTX 2080 SUPER", "GeForce RTX 2080 SUPER", 0, 0},
        {Q36_GPU_TURING, 7, 5, "NVIDIA GeForce RTX 2080", "GeForce RTX 2080", 0, 0},
        {Q36_GPU_TURING, 7, 5, "NVIDIA GeForce RTX 2080 with Max-Q Design", "GeForce RTX 2080 with Max-Q Design", 0, 0},
        {Q36_GPU_TURING, 7, 5, "NVIDIA GeForce RTX 2070 SUPER", "GeForce RTX 2070 SUPER", 0, 0},
        {Q36_GPU_TURING, 7, 5, "NVIDIA GeForce RTX 2070", "GeForce RTX 2070", 0, 0},
        {Q36_GPU_TURING, 7, 5, "NVIDIA GeForce RTX 2070 with Max-Q Design", "GeForce RTX 2070 with Max-Q Design", 0, 0},
        {Q36_GPU_TURING, 7, 5, "NVIDIA GeForce RTX 2060 SUPER", "GeForce RTX 2060 SUPER", 0, 0},
        {Q36_GPU_TURING, 7, 5, "NVIDIA GeForce RTX 2060", "GeForce RTX 2060", 0, 0},
        {Q36_GPU_TURING, 7, 5, "NVIDIA GeForce RTX 2060 with Max-Q Design", "GeForce RTX 2060 with Max-Q Design", 0, 0},
        {Q36_GPU_TURING, 7, 5, "Tesla T4", "NVIDIA T4", 0, 0},
        {Q36_GPU_TURING, 7, 5, "Quadro RTX 8000", "Quadro RTX 6000", 0, 0},
        {Q36_GPU_TURING, 7, 5, "Quadro RTX 5000", "Quadro RTX 4000", 0, 0},
        {Q36_GPU_TURING, 7, 5, "Quadro RTX 3000", NULL, 0, 0},

        /* Turing without Tensor Cores (sm_75: GTX 16xx / T-series) */
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA GeForce GTX 1660 Ti", "GeForce GTX 1660 Ti", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA GeForce GTX 1660 Ti with Max-Q Design", "GeForce GTX 1660 Ti with Max-Q Design", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA GeForce GTX 1660 SUPER", "GeForce GTX 1660 SUPER", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA GeForce GTX 1660", "GeForce GTX 1660", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA GeForce GTX 1650 SUPER", "GeForce GTX 1650 SUPER", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA GeForce GTX 1650 Ti", "GeForce GTX 1650 Ti", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA GeForce GTX 1650", "GeForce GTX 1650", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA GeForce GTX 1650 with Max-Q Design", "GeForce GTX 1650 with Max-Q Design", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "Quadro T2000", "Quadro T1000", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA T1000", "NVIDIA T1000 8GB", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA T600", "NVIDIA T400", 0, 0},
        {Q36_GPU_TURING_GTX, 7, 5, "NVIDIA T400 4GB", NULL, 0, 0},

        /* Volta (sm_70 / sm_72) */
        {Q36_GPU_VOLTA, 7, 0, "NVIDIA TITAN V", "TITAN V", 0, 0},
        {Q36_GPU_VOLTA, 7, 0, "Tesla V100-SXM2-16GB", "Tesla V100-SXM2-32GB", 0, 0},
        {Q36_GPU_VOLTA, 7, 0, "Tesla V100-PCIE-16GB", "Tesla V100-PCIE-32GB", 0, 0},
        {Q36_GPU_VOLTA, 7, 0, "Tesla V100S-PCIE-32GB", "Quadro GV100", 0, 0},
        {Q36_GPU_VOLTA, 7, 2, "Xavier", NULL, 0, 0},

        /* Pascal / NVIDIA 1000 series (sm_60 / sm_61) */
        {Q36_GPU_PASCAL, 6, 0, "Tesla P100-SXM2-16GB", "Tesla P100-PCIE-16GB", 0, 0},
        {Q36_GPU_PASCAL, 6, 0, "Tesla P100-PCIE-12GB", "Quadro GP100", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA TITAN Xp", "TITAN Xp", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA TITAN X (Pascal)", "TITAN X (Pascal)", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1080 Ti", "GeForce GTX 1080 Ti", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1080", "GeForce GTX 1080", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1080 with Max-Q Design", "GeForce GTX 1080 with Max-Q Design", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1070 Ti", "GeForce GTX 1070 Ti", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1070", "GeForce GTX 1070", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1070 with Max-Q Design", "GeForce GTX 1070 with Max-Q Design", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1060 6GB", "GeForce GTX 1060 6GB", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1060 3GB", "GeForce GTX 1060 3GB", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1060", "GeForce GTX 1060", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1060 with Max-Q Design", "GeForce GTX 1060 with Max-Q Design", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1050 Ti", "GeForce GTX 1050 Ti", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1050 Ti with Max-Q Design", "GeForce GTX 1050 Ti with Max-Q Design", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1050", "GeForce GTX 1050", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GTX 1050 with Max-Q Design", "GeForce GTX 1050 with Max-Q Design", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "NVIDIA GeForce GT 1030", "GeForce GT 1030", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "Tesla P40", "Tesla P4", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "Quadro P6000", "Quadro P5000", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "Quadro P4000", "Quadro P2200", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "Quadro P2000", "Quadro P1000", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "Quadro P620", "Quadro P600", 0, 0},
        {Q36_GPU_PASCAL, 6, 1, "Quadro P400", NULL, 0, 0},
    };

    if (!name) return Q36_GPU_NONE;
    for (size_t i = 0; i < sizeof(devices) / sizeof(devices[0]); ++i) {
        if (devices[i].major != major || devices[i].minor != minor) continue;
        if (strcmp(devices[i].name, name) != 0 &&
            (!devices[i].alias || strcmp(devices[i].alias, name) != 0))
            continue;
        if (devices[i].max_memory &&
            (total_global_mem < devices[i].min_memory || total_global_mem >= devices[i].max_memory))
            continue;
        return devices[i].profile;
    }
    return Q36_GPU_NONE;
}

static inline int q36_has_request_rules(int profile) {
    switch (profile) {
    case Q36_GPU_4090:
    case Q36_GPU_5090:
    case Q36_GPU_PRO6000:
    case Q36_GPU_L40S:
        return 1;
    default:
        return 0;
    }
}

#define Q36_ROW(n) (UINT32_C(1) << (n))
#define Q36_ROWS(first, last) (Q36_ROW((last) + 1) - Q36_ROW(first))
#define Q36_ANY_ROW Q36_ROWS(0, 16)

/* Use the full logical request in both phases, before splitting into forwards.
 * Cold means the chain has not run a forward when the request begins.
 * Row 0 covers requests outside the measured matrix. */
static inline uint32_t q36_request_row(int reused, int fresh, int cold) {
    enum { ANY_TEMPERATURE = -1 };
    static const struct {
        int reused, fresh;
        int cold;
    } shapes[] = {
        {   0,    64, 1 },
        {   0,   512, 0 },
        {   0,    64, 0 },
        {   0,   512, 1 },
        {   0,  2048, ANY_TEMPERATURE },
        {   0,  4096, ANY_TEMPERATURE },
        {   0,  8192, ANY_TEMPERATURE },
        {   0, 16384, ANY_TEMPERATURE },
        {   0,   663, ANY_TEMPERATURE },
        { 720,  1234, ANY_TEMPERATURE },
        {1986,  2262, ANY_TEMPERATURE },
        {4335,  1406, ANY_TEMPERATURE },
        {5785,  1298, ANY_TEMPERATURE },
        {7137,   904, ANY_TEMPERATURE },
        {8065,   348, ANY_TEMPERATURE },
        {8880,    35, ANY_TEMPERATURE },
    };

    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        if (shapes[i].reused == reused && shapes[i].fresh == fresh &&
            (shapes[i].cold == ANY_TEMPERATURE || shapes[i].cold == (cold != 0)))
            return Q36_ROW(i + 1);
    }
    return Q36_ROW(0);
}

static inline unsigned q36_row_features(int profile, uint32_t rows, int generation) {
    struct PhaseRules { uint32_t read, generate; };
    /* General permissions include row 0. Each allowlist applies to measured rows. */
    enum {
        RTX4090_TILED_MATMUL_ROWS = Q36_ANY_ROW &
            ~(Q36_ROW(2) | Q36_ROW(4) | Q36_ROW(9) | Q36_ROWS(15, 16)),
    };
    static const struct PhaseRules rtx4090[13] = {
        { Q36_ANY_ROW & ~Q36_ROWS(14, 15), Q36_ANY_ROW }, /* prompt cache */
        { 0, Q36_ANY_ROW }, /* expert route */
        { Q36_ANY_ROW, Q36_ANY_ROW }, /* flash attn */
        { Q36_ANY_ROW, 0 }, /* async copies */
        { 0, Q36_ANY_ROW }, /* short matmul */
        { RTX4090_TILED_MATMUL_ROWS, RTX4090_TILED_MATMUL_ROWS }, /* tiled matmul */
        { Q36_ANY_ROW, Q36_ANY_ROW }, /* activation cache */
        { Q36_ANY_ROW, Q36_ANY_ROW }, /* shared swiglu */
        { Q36_ANY_ROW, 0 }, /* fused norm */
        { 0, 0 }, /* dnconv */
        { Q36_ROW(1), Q36_ANY_ROW & ~Q36_ROW(14) }, /* dnrec */
        { Q36_ANY_ROW, Q36_ANY_ROW }, /* expert matmul */
        { Q36_ROW(16), 0 }, /* long attn */
    };
    static const struct PhaseRules rtx5090[13] = {
        { Q36_ANY_ROW & ~Q36_ROWS(13, 16),
          Q36_ANY_ROW & ~Q36_ROW(16) }, /* prompt cache */
        { 0, 0 }, /* expert route */
        { Q36_ANY_ROW, Q36_ROWS(9, 16) }, /* flash attn */
        { Q36_ANY_ROW,
          Q36_ANY_ROW & ~(Q36_ROW(10) | Q36_ROW(12) | Q36_ROW(14)) }, /* async copies */
        { 0, 0 }, /* short matmul */
        { Q36_ROWS(5, 14), Q36_ROWS(5, 14) & ~Q36_ROW(12) }, /* tiled matmul */
        { Q36_ANY_ROW, 0 }, /* activation cache */
        { Q36_ANY_ROW, Q36_ANY_ROW }, /* shared swiglu */
        { 0, 0 }, /* fused norm */
        { 0, 0 }, /* dnconv */
        { Q36_ROW(1), Q36_ANY_ROW }, /* dnrec */
        { Q36_ANY_ROW, 0 }, /* expert matmul */
        { Q36_ROW(16), 0 }, /* long attn */
    };
    static const struct PhaseRules pro6000[13] = {
        { Q36_ANY_ROW & ~Q36_ROWS(14, 15),
          Q36_ANY_ROW & ~Q36_ROWS(14, 16) }, /* prompt cache */
        { 0, Q36_ROW(14) }, /* expert route */
        { Q36_ANY_ROW, Q36_ANY_ROW }, /* flash attn */
        { Q36_ANY_ROW & ~Q36_ROW(1), 0 }, /* async copies */
        { 0, Q36_ROW(10) }, /* short matmul */
        { Q36_ROWS(5, 8) | Q36_ROWS(10, 13), 0 }, /* tiled matmul */
        { 0, 0 }, /* activation cache */
        { Q36_ANY_ROW, Q36_ANY_ROW }, /* shared swiglu */
        { Q36_ANY_ROW, 0 }, /* fused norm */
        { 0, 0 }, /* dnconv */
        { 0, 0 }, /* dnrec */
        { Q36_ANY_ROW, 0 }, /* expert matmul */
        { Q36_ROW(16), Q36_ROW(16) }, /* long attn */
    };
    static const struct PhaseRules l40s[13] = {
        { Q36_ANY_ROW & ~Q36_ROWS(13, 15), Q36_ANY_ROW }, /* prompt cache */
        { Q36_ANY_ROW, Q36_ANY_ROW & ~Q36_ROW(12) }, /* expert route */
        { Q36_ROW(8) | Q36_ROW(13) | Q36_ROW(16), 0 }, /* flash attn */
        { Q36_ANY_ROW, Q36_ANY_ROW & ~Q36_ROW(10) }, /* async copies */
        { Q36_ROW(9), Q36_ANY_ROW }, /* short matmul */
        { Q36_ROWS(5, 8) | Q36_ROW(10) | Q36_ROWS(12, 14), 0 }, /* tiled matmul */
        { Q36_ROW(2) | Q36_ROWS(4, 15), 0 }, /* activation cache */
        { 0, Q36_ROW(4) | Q36_ROW(8) | Q36_ROW(13) | Q36_ROW(15) }, /* shared swiglu */
        { 0, 0 }, /* fused norm */
        { Q36_ROW(9), 0 }, /* dnconv */
        { Q36_ROW(1), 0 }, /* dnrec */
        { Q36_ANY_ROW, Q36_ANY_ROW }, /* expert matmul */
        { 0, 0 }, /* long attn */
    };

    const struct PhaseRules *rules;
    switch (profile) {
    case Q36_GPU_4090:
        rules = rtx4090;
        break;
    case Q36_GPU_5090:
        rules = rtx5090;
        break;
    case Q36_GPU_PRO6000:
        rules = pro6000;
        break;
    case Q36_GPU_L40S:
        rules = l40s;
        break;
    default:
        return 0;
    }
    unsigned permissions = 0;
    for (unsigned i = 0; i < 13; i++) {
        uint32_t allowed = generation ? rules[i].generate : rules[i].read;
        if (allowed & rows) permissions |= 1u << i;
    }
    return permissions & Q36_AVAILABLE_FEATURES;
}

/* Capacity and initialization use the union of the permitted requests and phases. */
static inline unsigned q36_device_features(int profile) {
    switch (profile) {
    case Q36_GPU_L4:
        return Q36_AVAILABLE_FEATURES;
    case Q36_GPU_A100:
    case Q36_GPU_3090:
    case Q36_GPU_AMPERE:
        return Q36_AVAILABLE_FEATURES & ~(Q36_EXPERT_ROUTE | Q36_SHARED_SWIGLU |
                                       Q36_FUSED_NORM | Q36_LONG_ATTN);
    case Q36_GPU_PRO4000:
    case Q36_GPU_HOPPER:
        return Q36_AVAILABLE_FEATURES & ~(Q36_ACTIVATION_CACHE | Q36_DNCONV |
                                       Q36_DNREC | Q36_LONG_ATTN);
    case Q36_GPU_TURING:
        return Q36_EXPERT_ROUTE | Q36_FLASH_ATTN | Q36_ASYNC_COPIES |
               Q36_SHORT_MATMUL | Q36_TILED_MATMUL | Q36_FUSED_NORM |
               Q36_DNCONV | Q36_DNREC;
    case Q36_GPU_VOLTA:
        return Q36_EXPERT_ROUTE | Q36_ASYNC_COPIES | Q36_SHORT_MATMUL |
               Q36_TILED_MATMUL | Q36_FUSED_NORM | Q36_DNCONV | Q36_DNREC;
    case Q36_GPU_TURING_GTX:
    case Q36_GPU_PASCAL:
        return Q36_EXPERT_ROUTE | Q36_ASYNC_COPIES | Q36_SHORT_MATMUL |
               Q36_FUSED_NORM | Q36_DNCONV | Q36_DNREC;
    case Q36_GPU_BATTLEMAGE:
        /* bits whose operations the SYCL table has, each with the bits of the path without a profile,
         * and no slower; measured on an Arc Pro B60 only (sycl/README.md) */
        return Q36_SHARED_SWIGLU | Q36_EXPERT_ROUTE | Q36_FUSED_NORM;
    case Q36_GPU_4090:
    case Q36_GPU_5090:
    case Q36_GPU_PRO6000:
    case Q36_GPU_L40S:
        return q36_row_features(profile, Q36_ANY_ROW, 0) |
               q36_row_features(profile, Q36_ANY_ROW, 1);
    default:
        return 0;
    }
}

static inline int q36_3090_uses_exact_cache(int reused, int fresh) {
    return (reused == 5785 && fresh == 1298) || (reused == 7137 && fresh == 904) ||
           (reused == 8065 && fresh == 348);
}

static inline unsigned q36_request_features(int profile, int reused, int fresh, int cold,
                                             int generation, int cache3090) {
    if (q36_has_request_rules(profile))
        return q36_row_features(profile, q36_request_row(reused, fresh, cold), generation);
    unsigned mask = q36_device_features(profile);
    if (profile == Q36_GPU_A100) {
        if (generation) mask &= ~(Q36_FLASH_ATTN | Q36_ASYNC_COPIES);
        else if (!(cold && reused == 0 && fresh == 64)) mask &= ~Q36_DNREC;
    }
    if (profile == Q36_GPU_3090 && cache3090 && q36_3090_uses_exact_cache(reused, fresh))
        mask &= ~Q36_PROMPT_CACHE;
    return mask;
}

static inline unsigned q36_default_features(int profile) {
    return q36_request_features(profile, 0, 0, 0, 0, 0);
}

#undef Q36_ANY_ROW
#undef Q36_ROWS
#undef Q36_ROW

#endif
