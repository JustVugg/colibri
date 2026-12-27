/* coli_sycl_absent.cpp — backend_cuda.h entry points that upstream's CUDA backend gained after this
 * backend was migrated (dev at bb70e197) and that have no SYCL implementation yet.
 *
 * An engine built with CUDA=1 or SYCL=1 on Linux links the backend's objects directly, so every
 * entry point it names must exist. Each definition here gives the answer backend_loader.c gives for
 * a DLL that lacks the symbol ("an older backend"): 0, or nothing for the ledger's notes. The
 * engines already take their other path on that answer -- the tier's own int4 slots instead of
 * coli_cuda_tensor_upload_g_at's arena, whole-matrix uploads instead of row ranges, the CPU for a
 * vision tower. Every definition is weak: the unit that implements one replaces it at link time
 * without touching this file, and the entry is then deleted here.
 *
 * This list is the engine-facing part of the porting gap; the chain's operations still to port are
 * the empty entries of g_cc_ops (chain_sycl.cpp). */
#include <cstddef>
#include "../backend_cuda.h"

#define COLI_SYCL_ABSENT extern "C" __attribute__((weak))

/* the ledger map (LEDGER_OUT): not kept by this backend */
COLI_SYCL_ABSENT void coli_cuda_ledger_label(const char *kind, const char *name) { (void)kind; (void)name; }
COLI_SYCL_ABSENT void coli_cuda_ledger_step(void) {}

/* a card that reads host memory as it is (address translation services, an integrated card's decode
 * computed in place): 0, the card has memory of its own */
COLI_SYCL_ABSENT int coli_cuda_device_ats(int device) { (void)device; return 0; }

/* an int4 matrix with group scales in an arena's slot: qwen36_tier.c's G_int4_arena stays off and its
 * slot arena (coli_cuda_slot_fill_s4, coli_cuda_tensor_at_g; COLI_CUDA_EXPERT_ARENA) does this work */
COLI_SYCL_ABSENT int coli_cuda_upload_g_at_ok(void) { return 0; }
COLI_SYCL_ABSENT int coli_cuda_tensor_upload_g_at(ColiCudaTensor **tensor, void *dev, size_t cap, const void *weights,
                                                  const float *scales, int fmt, int I, int O, int device, int gs) {
    (void)tensor; (void)dev; (void)cap; (void)weights; (void)scales; (void)fmt; (void)I; (void)O; (void)device; (void)gs;
    return 0;
}

/* a block-format (GGUF) matrix a range of rows at a time: 0 to the probe (tensor == NULL) too */
COLI_SYCL_ABSENT int coli_cuda_tensor_upload_rows(ColiCudaTensor **tensor, const void *weights, int fmt, int I, int O,
                                                  int device, int row0, int n) {
    (void)tensor; (void)weights; (void)fmt; (void)I; (void)O; (void)device; (void)row0; (void)n;
    return 0;
}

/* the Qwen family's vision tower: 0 leaves it to the CPU, the output untouched */
COLI_SYCL_ABSENT int coli_cuda_vision_linear(int device, float *y, const float *x, const float *w, int S, int I, int O) {
    (void)device; (void)y; (void)x; (void)w; (void)S; (void)I; (void)O;
    return 0;
}
COLI_SYCL_ABSENT int coli_cuda_vision_blocks(int device, float *x, int n, int heads, int D, int inter, float eps,
                                             const float *cos_t, const float *sin_t, const ColiCudaVisBlock *blocks,
                                             int count) {
    (void)device; (void)x; (void)n; (void)heads; (void)D; (void)inter; (void)eps; (void)cos_t; (void)sin_t; (void)blocks;
    (void)count;
    return 0;
}
