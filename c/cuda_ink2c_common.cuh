/* cuda_ink2c_common.cuh -- what the other cuda_ink2c_*.cuh files share, included first by cuda_inkc.cuh after
 * Inkling's kernels (it uses cuda_chain.cu's CcCtx, live(), fp(), fpw() and launched()):
 *   entry points     the backend's functions that Inkling-2's ops call (backend_cuda_ink2_*.cuh);
 *   switches         the prompt's, from inkling2_switches.h;
 *   device helpers   cp.async, K/V loads, Q8 quantization, sums in a fixed order, tensor-core fragments,
 *                    warp shuffles for CUDA and HIP;
 *   host helpers     the card's probe, the L2 discards, FP32 to FP16, a buffer's view;
 *   the decode graph a decode step captured once and replayed as a CUDA graph. */
/* ---- host helpers -------------------------------------------------------------------------------- */

/* The card's Q36_GPU_* from the driver alone, for an engine that asks before cc_init: cc_probe_qwen36_profile_
 * answers for the chain's current context, which the engine brings up after it has planned the memory. */
static int cc_ink2_device_profile_(int device) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) { (void)cudaGetLastError(); return Q36_GPU_NONE; }
    return q36_cuda_device_profile(prop.major, prop.minor, prop.name, prop.totalGlobalMem);
}
