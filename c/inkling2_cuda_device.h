/* Inkling's physical card tag. Do not broaden Qwen's selectors or treat all
 * workstation variants of the RTX PRO 6000 as the measured Server Edition. */
#ifndef INKLING2_CUDA_DEVICE_H
#define INKLING2_CUDA_DEVICE_H
#include "qwen36_cuda_profile.h"

/* Distinct from the Q36_GPU_* values returned by older private backends. */
enum { INK2_GPU_PRO6000_SERVER = 0x10000 };
static inline int ink2_cuda_card_kind(int profile, int major, int minor, const char *name) {
    if (profile == Q36_GPU_PRO6000 && major == 12 && minor == 0 && name &&
        strcmp(name, "NVIDIA RTX PRO 6000 Blackwell Server Edition") == 0)
        return INK2_GPU_PRO6000_SERVER;
    return profile;
}
static inline int ink2_cuda_single_kernels(int card) {
    return card == Q36_GPU_L4 || card == INK2_GPU_PRO6000_SERVER;
}
#endif
