#ifndef INKLING2_CUDA_DEVICE_H
#define INKLING2_CUDA_DEVICE_H
#include "qwen36_cuda_profile.h"

/* Qwen's L4 class also includes L2, L20 and many consumer Ada GPUs. Only a
 * physical L4 may select Inkling's dedicated implementation. Use a distinct
 * tag so an older module's generic Qwen profile cannot activate it. */
enum { INK2_GPU_L4 = 0x10001 };
static inline int ink2_cuda_card_kind(int major, int minor, const char *name) {
    return major == 8 && minor == 9 && name && (!strcmp(name, "NVIDIA L4") || !strcmp(name, "L4"))
           ? INK2_GPU_L4 : Q36_GPU_NONE;
}
#endif
