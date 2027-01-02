/* backend_gpu_compat.h — one GPU backend source, two vendors.
 * Same pattern as compat.h for Windows: every platform difference lives in
 * this header and backend_cuda.cu stays untouched. Compiled by nvcc this is
 * a pass-through to the CUDA runtime (and mma.h for the tensor-core paths);
 * compiled by hipcc (ROCm, HIP=1) it maps the CUDA runtime surface
 * backend_cuda.cu uses onto HIP 1:1. The kernel language (__global__,
 * __shared__, <<<>>>) is shared syntax.
 *
 * COLI_GPU_HAS_WMMA: the WMMA tensor-core kernels are guarded by
 * __CUDA_ARCH__ >= 700 (device side) and by this flag at the host dispatch
 * sites. Under HIP, __CUDA_ARCH__ is not defined by hipcc, so we define it
 * here to 700 to activate the WMMA kernel bodies (the guard is a minimum
 * threshold; 700 satisfies >= 700). Note: the grouped_s4_wmma kernel has a
 * stricter guard of __CUDA_ARCH__ >= 750, so it stays a no-op even with
 * __CUDA_ARCH__=700 — see HIP-KNOWN-BUGS.md BUG-002.
 * rocWMMA provides float16_t and the fragment/mma_sync API; the CUDA
 * __half and nvcuda::wmma names are mapped to their rocWMMA equivalents.
 * Note: grouped_s4_wmma uses wmma::experimental::precision::s4 (4-bit)
 * which has no rocWMMA equivalent — that kernel stays a no-op under HIP
 * and falls back to quant_matmul.
 *
 * COLI_GPU_PORTABLE_ONLY: the input of the SYCL migration (c/sycl/, dpct over
 * these sources). Every NVIDIA-only construct the migration tool cannot carry
 * is compiled out behind it -- the WMMA and mma.sync tensor-core kernels and
 * their host gates, the inline PTX (cp.async, ldmatrix, griddepcontrol), the
 * stream-ordered allocator's pool, cuda_fp8.h's conversions, batched copies --
 * so what the tool sees is the plain CUDA C the HIP arm already runs on. The
 * host dispatch then takes the same fallbacks as COLI_HIP_NO_WMMA (the block
 * kernels, the warp kernels, hcg_ok/tcg_ok 0). Undefined for nvcc and hipcc
 * builds: nothing in them changes. */
#ifndef COLIBRI_BACKEND_GPU_COMPAT_H
#define COLIBRI_BACKEND_GPU_COMPAT_H

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
/* The DeepSeek V4 backend was written against CUDA's spellings. Map the two
 * bf16 names it uses that HIP spells differently, as llama.cpp's
 * ggml/src/ggml-cuda/vendors/hip.h does. The fp8 names live in
 * backend_cuda_dsv4_quant.cuh: <hip/hip_fp8.h> has the OCP e4m3 type only
 * from ROCm 6.3, and backend_cuda.cu (built by the ROCm 6.2 CI image) does
 * not need it. */
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;
/* HIP's __shfl_*_sync takes a 64-bit mask, which is not the CUDA contract the
 * backend is written to. Map to the legacy intrinsics (the mask is dropped),
 * as llama.cpp's vendors/hip.h does. Without a width the group is 32 lanes,
 * CUDA's warp, not warpSize: the callers' lanes are threadIdx.x & 31, so a
 * wave64 target (GCN, CDNA) shuffles in 32-lane groups too, like bd_shfl and
 * cc_shfl_xor. Run on RDNA only. */
#define COLI_SHFL_WIDTH(_0, width, ...) width
#define __shfl_sync(mask, var, lane, ...)      __shfl(var, lane, COLI_SHFL_WIDTH(_0, ##__VA_ARGS__, 32))
#define __shfl_up_sync(mask, var, lane, ...)   __shfl_up(var, lane, COLI_SHFL_WIDTH(_0, ##__VA_ARGS__, 32))
#define __shfl_down_sync(mask, var, lane, ...) __shfl_down(var, lane, COLI_SHFL_WIDTH(_0, ##__VA_ARGS__, 32))
#define __shfl_xor_sync(mask, var, lane, ...)  __shfl_xor(var, lane, COLI_SHFL_WIDTH(_0, ##__VA_ARGS__, 32))
/* rocWMMA requires matrix cores (MFMA: gfx908+, WMMA: gfx11xx); on other
 * targets (gfx906, gfx101x, gfx103x) its headers static_assert. The Makefile
 * passes -DCOLI_HIP_NO_WMMA for those archs: the WMMA kernel bodies stay
 * compiled out (__CUDA_ARCH__ undefined fails the >= 700 guard) and the host
 * dispatch sites fall back via COLI_GPU_HAS_WMMA=0, same as pre-Volta CUDA.
 * The flag must be set for BOTH hipcc passes (host + device) — an arch-macro
 * check here would let the host dispatch kernels whose bodies were compiled
 * out, silently computing nothing. */
#ifndef COLI_HIP_NO_WMMA
#if __has_include(<rocwmma/rocwmma.hpp>)
#include <rocwmma/rocwmma.hpp>
#define COLI_GPU_HAS_WMMA        1
/* rocWMMA has no sub-byte fragments (no s4/int4 precision), and the
 * grouped_s4_wmma body is guarded by __CUDA_ARCH__ >= 750, which the 700
 * defined below does not reach: its body is compiled OUT. The host gate
 * used to test rocWMMA availability alone, took the branch, launched three
 * empty kernels and returned the previous call's output untouched (#1499).
 * A second flag for the one kernel that needs more than WMMA. */
#define COLI_GPU_HAS_S4_WMMA     0
#define __CUDA_ARCH__            700
#define __half                  rocwmma::float16_t
namespace nvcuda { namespace wmma = ::rocwmma; }
#define __syncwarp()            __syncthreads()
#else
/* WMMA-capable arch but no headers: stop loudly rather than silently build
 * a binary with the tensor-core kernels disabled. */
#error "rocWMMA headers not found. Install rocwmma-dev (or rocm-hip-runtime-dev), or build for a non-WMMA arch (see NO_WMMA_ARCHS in the Makefile)."
#endif
#else
/* Arch has no matrix cores: rocWMMA is not needed and not included. */
#define COLI_GPU_HAS_WMMA        0
#define COLI_GPU_HAS_S4_WMMA     0
#define __syncwarp()            __syncthreads()
#endif
#define cudaError_t              hipError_t
#define cudaSuccess              hipSuccess
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorNoKernelImageForDevice hipErrorNoBinaryForGpu
#define cudaErrorInvalidDeviceFunction hipErrorInvalidDeviceFunction
#define cudaErrorLaunchFailure hipErrorLaunchFailure
#define cudaErrorLaunchOutOfResources hipErrorLaunchOutOfResources
#define cudaDeviceReset hipDeviceReset
typedef hipFuncAttributes cudaFuncAttributes;
#define cudaFuncGetAttributes hipFuncGetAttributes
#define cudaDevAttrCooperativeLaunch hipDeviceAttributeCooperativeLaunch
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel
#define cudaErrorNotReady        hipErrorNotReady
#define cudaGetErrorString       hipGetErrorString
#define cudaGetLastError         hipGetLastError
#define cudaPeekAtLastError      hipPeekAtLastError   /* cu_xb.cu */
typedef hipPointerAttribute_t cudaPointerAttributes;   /* cu_xb.cu: is a source page-locked host memory */
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaMemoryTypeHost       hipMemoryTypeHost
#define cudaSetDevice            hipSetDevice
#define cudaGetDeviceCount       hipGetDeviceCount
#define cudaDeviceProp           hipDeviceProp_t
#define cudaGetDeviceProperties  hipGetDeviceProperties
#define cudaDevAttrIntegrated    hipDeviceAttributeIntegrated
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrPageableMemoryAccess hipDeviceAttributePageableMemoryAccess
#define cudaDevAttrPageableMemoryAccessUsesHostPageTables hipDeviceAttributePageableMemoryAccessUsesHostPageTables
#define cudaDeviceGetAttribute  hipDeviceGetAttribute
#define cudaDeviceCanAccessPeer  hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define cudaErrorHostMemoryAlreadyRegistered hipErrorHostMemoryAlreadyRegistered
#define cudaErrorPeerAccessAlreadyEnabled  hipErrorPeerAccessAlreadyEnabled
#define cudaProfilerStart        hipProfilerStart
#define cudaProfilerStop         hipProfilerStop
#define cudaPointerAttributes    hipPointerAttribute_t
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaMemoryTypeHost       hipMemoryTypeHost
#define cudaMalloc               hipMalloc
#define cudaMallocManaged        hipMallocManaged
#define cudaFree                 hipFree
#define cudaMemcpy               hipMemcpy
#define cudaMemcpy2D             hipMemcpy2D
#define cudaMemcpy2DAsync        hipMemcpy2DAsync
#define cudaFuncSetAttribute(func, attr, value) \
    hipFuncSetAttribute((const void *)(func), (hipFuncAttribute)(attr), (int)(value))
#define cudaGetDevice            hipGetDevice
#define cudaSetDeviceFlags       hipSetDeviceFlags    /* backend_cuda_ink.cu: spin-sync */
#define cudaDeviceScheduleSpin   hipDeviceScheduleSpin
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaMemcpyAsync          hipMemcpyAsync
#define cudaMemcpyToSymbol       hipMemcpyToSymbol   /* fmt=6 E8 codebook upload */
#define cudaMemcpyHostToDevice   hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost   hipMemcpyDeviceToHost
#define cudaMemGetInfo           hipMemGetInfo
#define cudaStream_t             hipStream_t
#define cudaStreamCreate         hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking    hipStreamNonBlocking
#define cudaStreamDestroy        hipStreamDestroy
#define cudaStreamSynchronize    hipStreamSynchronize
#define cudaStreamWaitEvent      hipStreamWaitEvent
#define cudaGraph_t              hipGraph_t
#define cudaGraphExec_t          hipGraphExec_t
#define cudaGraphDestroy         hipGraphDestroy
#define cudaGraphExecDestroy     hipGraphExecDestroy
#define cudaGraphLaunch          hipGraphLaunch
#define cudaStreamBeginCapture   hipStreamBeginCapture
#define cudaStreamEndCapture     hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
/* CUDA's cudaGraphInstantiate(exec, graph, flags) has no 1:1 HIP twin before
 * HIP 7; hipGraphInstantiate takes error-node/log arguments instead. */
static inline hipError_t cudaGraphInstantiate(hipGraphExec_t *exec,
                                              hipGraph_t graph,
                                              unsigned long long flags) {
    (void)flags;
    return hipGraphInstantiate(exec, graph, nullptr, nullptr, 0);
}
#define cudaDeviceSynchronize    hipDeviceSynchronize
#define cudaEvent_t              hipEvent_t
#define cudaEventCreate          hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDisableTiming   hipEventDisableTiming
#define cudaEventDestroy         hipEventDestroy
#define cudaEventRecord          hipEventRecord
#define cudaEventSynchronize     hipEventSynchronize
#define cudaEventQuery           hipEventQuery
#define cudaStreamQuery          hipStreamQuery       /* cuda_chain.cu: a signal's flush */
#define cudaEventElapsedTime     hipEventElapsedTime
#define cudaMallocHost           hipHostMalloc
#define cudaFreeHost             hipHostFree
/* cuda_chain.cu: mapped host buffers: the chain's doorbells (a kernel spins on a word the host writes, the host on one
 * a kernel writes) and the rows the two hand each other every step. On Windows every mapped allocation is made
 * coherent, as the reference engine's host_alloc does there: the card reads the host's rows of each step, not a copy of
 * them its caches kept from the step before. (The doorbells alone worked either way on an RX 6700 XT; what held them
 * there was the driver's batching, cc_flush_on.) COLI_HIP_MAPPED_COHERENT=0: the flags as asked */
static inline hipError_t coli_hip_host_alloc(void **p, size_t bytes, unsigned int flags) {
#if defined(_WIN32)
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_HIP_MAPPED_COHERENT"); on = !(e && *e == '0'); }
    if (on && (flags & hipHostMallocMapped)) flags |= hipHostMallocCoherent;
#endif
    return hipHostMalloc(p, bytes, flags);
}
template <typename T> static inline hipError_t coli_hip_host_alloc(T **p, size_t bytes, unsigned int flags) {
    return coli_hip_host_alloc(reinterpret_cast<void **>(p), bytes, flags);
}
#define cudaHostAlloc            coli_hip_host_alloc
#define cudaHostAllocMapped      hipHostMallocMapped
#define cudaHostAllocPortable    hipHostMallocPortable   /* cu_xb.cu: the tier's host pool and scratch */
#define cudaHostAllocWriteCombined hipHostMallocWriteCombined
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaHostRegister         hipHostRegister      /* the qwen36 tier's host pool */
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostUnregister       hipHostUnregister
#define cudaPointerAttributes    hipPointerAttribute_t
#define cudaPointerGetAttributes hipPointerGetAttributes   /* cu_xb.cu */
#define cudaMemoryTypeHost       hipMemoryTypeHost        /* cu_xb.cu */
#define cudaMemcpyDefault        hipMemcpyDefault
#define cudaMemcpyHostToHost     hipMemcpyHostToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyPeer           hipMemcpyPeer
#define cudaMemcpyPeerAsync      hipMemcpyPeerAsync
#define cudaMemsetAsync          hipMemsetAsync
#define cudaMallocAsync          hipMallocAsync      /* gemv_i8_w4's split-K partials */
#define cudaFreeAsync            hipFreeAsync
#define cudaMemset               hipMemset
/* Device-side kernel abort (weight_at's undecodable-format backstop,
 * backend_cuda.cu). CUDA's __trap() intrinsic has no HIP name-twin; HIP
 * device code aborts via abort() -- the same mapping hipify applies. NVCC
 * never sees this define, so the CUDA-side semantics the fmt trap test pins
 * (kernel aborts, context poisoned) are untouched. Under HIP this makes the
 * refusal COMPILE; its runtime behavior on AMD silicon is not verified by
 * this repo's tests (same hardware caveat as the rest of this HIP arm). */
#define __trap                   abort
/* CUDA's __byte_perm (prmt) as AMD's v_perm_b32. HIP's own picks each byte by indexing a byte
 * array of x and y, four indexed loads a call: an IQ4_NL or IQ4_XS GEMV (four of them a word of
 * weights) ran at 26-29 GB/s on a Radeon 8060S, where IQ3_XXS's ran at 76. The selector's nibbles
 * (bits 0-2 of each, CUDA's default mode) become v_perm's bytes: 0-3 x's bytes, 4-7 y's. */
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
__device__ __forceinline__ unsigned int coli_byte_perm(unsigned int x, unsigned int y, unsigned int s) {
    const unsigned int sel = (s & 0x7u) | ((s & 0x70u) << 4) | ((s & 0x700u) << 8) | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}
#define __byte_perm              coli_byte_perm
#endif
#else
#include <cuda_runtime.h>
#if !defined(COLI_GPU_PORTABLE_ONLY)
#include <mma.h>
#define COLI_GPU_HAS_WMMA        1
/* nvcuda::wmma::experimental::precision::s4 exists here; the kernel body still
 * needs sm_75+, which the host checks at run time from the device's compute
 * capability (see the grouped_s4_wmma dispatch in backend_cuda.cu). */
#define COLI_GPU_HAS_S4_WMMA     1
#else
/* the migration's input: no tensor-core kernels (their bodies are compiled out
 * with the same guard), so the host gates fall back as under COLI_HIP_NO_WMMA */
#include <cuda_fp16.h>   /* __half (the f16 KV mirrors): mma.h brought it in above */
#define COLI_GPU_HAS_WMMA        0
#define COLI_GPU_HAS_S4_WMMA     0
#endif
#endif

/* Programmatic dependent launch (sm_90 and later). A kernel coli_launch starts may be set up
 * while the kernel before it on the stream ends, so the launch's latency and the last blocks'
 * tail no longer leave the device idle between them. Such a kernel's first statement is
 * COLI_PDL_WAIT(): it returns once every grid before it on the stream has completed and its
 * writes are visible, so the kernel reads and writes what it would after a plain launch.
 * Elsewhere (HIP, older archs, COLI_CUDA_PDL=0, a fatbin whose code for this device was built
 * below sm_90, the legacy default stream) coli_launch is a plain launch and the wait returns at
 * once. */
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(COLI_GPU_PORTABLE_ONLY)
#define COLI_PDL_WAIT()          asm volatile("griddepcontrol.wait;" ::: "memory")
#define COLI_PDL_TRIGGER()       asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define COLI_PDL_WAIT()          ((void)0)
#define COLI_PDL_TRIGGER()       ((void)0)
#endif
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP__) && !defined(COLI_GPU_PORTABLE_ONLY)
#include <cstdlib>
__global__ static void coli_pdl_probe_k(void) {}
/* per translation unit (each .cu's fatbin is probed): on where the device is sm_90 or later
 * and this unit's code for it was compiled from sm_90 or later (code JIT-compiled from older
 * PTX has no wait in its kernels) */
static inline int coli_pdl_on(void) {
    static const int has_sm90 = []() -> int {
        const char *e = std::getenv("COLI_CUDA_PDL");
        if (e && *e == '0') return 0;
        int nd = 0;
        if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= 0) { (void)cudaGetLastError(); return 0; }
        if (nd > 16) nd = 16;
        for (int i = 0; i < nd; i++) {
            int maj = 0;
            if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, i) == cudaSuccess && maj >= 9)
                return 1;
        }
        (void)cudaGetLastError();
        return 0;
    }();
    if (!has_sm90) return 0;
    static signed char on[16];
    static unsigned char known[16];
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 16) { (void)cudaGetLastError(); return 0; }
    if (!known[d]) {
        int major = 0;
        cudaFuncAttributes fa;
        on[d] = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess && major >= 9 &&
                cudaFuncGetAttributes(&fa, coli_pdl_probe_k) == cudaSuccess && fa.ptxVersion >= 90;
        (void)cudaGetLastError();
        known[d] = 1;
    }
    return on[d];
}
template <typename... P, typename... A>
static inline void coli_launch(void (*k)(P...), dim3 g, dim3 b, size_t sm, cudaStream_t st, A... a) {
    if (st && coli_pdl_on()) {   /* not the legacy default stream, which joins the others */
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cf = {};
        cf.gridDim = g; cf.blockDim = b; cf.dynamicSmemBytes = sm; cf.stream = st; cf.attrs = at; cf.numAttrs = 1;
        (void)cudaLaunchKernelEx(&cf, k, a...);   /* an error stays for the caller's cudaGetLastError */
        return;
    }
    k<<<g, b, sm, st>>>(a...);
}
#elif defined(COLI_GPU_PORTABLE_ONLY)
/* The migration's input: a plain launch as a macro. The migration tool migrates a launch it sees
 * the kernel of; one through a kernel pointer (the template above) or inside a macro it does not,
 * so c/sycl/tools/dpct-prep.py expands this macro at every call site before the tool runs (a
 * kernel with template arguments carries commas a macro cannot pass: the script splits on the
 * brackets, which is why the sites are not parenthesised here). */
#define coli_launch(k, g, b, sm, st, ...) k<<<g, b, sm, st>>>(__VA_ARGS__)
#else
/* COLI_KTIME=1 (a measuring build's switch, off otherwise): each launch followed by a timed event on its stream, the time
 * from the stream's event before to it summed by kernel (its parameters' types and grid) and printed to stderr every
 * 8192 launches: each kernel's time on the device with what it waited for, no launch serialized */
#include <cstdio>
#include <cstring>
struct ColiKtEv { const char *sig; unsigned gx; cudaStream_t st; cudaEvent_t ev; };
struct ColiKtSum { const char *sig; unsigned gx; double ms; long n; };
static inline int coli_kt_on(void) { static int on = -1; if (on < 0) { const char *e = std::getenv("COLI_KTIME"); on = e && *e == '1'; } return on; }
/* one record for the whole library (inline: every translation unit's launches in one order) */
inline ColiKtEv g_kt_ev[8192]; inline int g_kt_n; inline ColiKtSum g_kt_sum[1024]; inline int g_kt_ns;
inline cudaStream_t g_kt_lst[16]; inline cudaEvent_t g_kt_lev[16]; inline int g_kt_nl;
inline void coli_kt_flush(void) {
    if (!g_kt_n) return;
    (void)cudaEventSynchronize(g_kt_ev[g_kt_n - 1].ev);
    for (int i = 0; i < g_kt_n; i++) {
        ColiKtEv &e = g_kt_ev[i];
        int j = 0;
        while (j < g_kt_nl && g_kt_lst[j] != e.st) j++;
        if (j < g_kt_nl) {
            float ms = 0.f;
            (void)cudaEventSynchronize(e.ev);
            if (cudaEventElapsedTime(&ms, g_kt_lev[j], e.ev) == cudaSuccess && ms < 50.f) {
                int k = 0;
                while (k < g_kt_ns && !(std::strcmp(g_kt_sum[k].sig, e.sig) == 0 && g_kt_sum[k].gx == e.gx)) k++;
                if (k == g_kt_ns && g_kt_ns < 1024) g_kt_sum[g_kt_ns++] = {e.sig, e.gx, 0.0, 0};
                if (k < g_kt_ns) { g_kt_sum[k].ms += ms; g_kt_sum[k].n++; }
            }
            (void)cudaEventDestroy(g_kt_lev[j]);
            g_kt_lev[j] = e.ev;
        } else if (g_kt_nl < 16) { g_kt_lst[g_kt_nl] = e.st; g_kt_lev[g_kt_nl++] = e.ev; }
        else (void)cudaEventDestroy(e.ev);
    }
    (void)cudaGetLastError();
    g_kt_n = 0;
    double tot = 0; long cnt = 0;
    for (int k = 0; k < g_kt_ns; k++) { tot += g_kt_sum[k].ms; cnt += g_kt_sum[k].n; }
    std::fprintf(stderr, "[ktime] %ld launches %.1f ms\n", cnt, tot);
    for (int r = 0; r < 60 && r < g_kt_ns; r++) {
        int best = -1;
        for (int k = 0; k < g_kt_ns; k++) if (g_kt_sum[k].n >= 0 && (best < 0 || g_kt_sum[k].ms > g_kt_sum[best].ms)) best = k;
        if (best < 0) break;
        const char *q = std::strstr(g_kt_sum[best].sig, "P = ");
        std::fprintf(stderr, "[ktime] %9.2f ms %7ld g%-6u %.150s\n", g_kt_sum[best].ms, g_kt_sum[best].n, g_kt_sum[best].gx, q ? q : g_kt_sum[best].sig);
        g_kt_sum[best].n = -1 - g_kt_sum[best].n;   /* printed: hidden from the next pick */
    }
    for (int k = 0; k < g_kt_ns; k++) if (g_kt_sum[k].n < 0) g_kt_sum[k].n = -1 - g_kt_sum[k].n;
}
template <typename... P, typename... A>
static inline void coli_launch(void (*k)(P...), dim3 g, dim3 b, size_t sm, cudaStream_t st, A... a) {
    k<<<g, b, sm, st>>>(a...);
    if (coli_kt_on()) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreate(&ev) == cudaSuccess && cudaEventRecord(ev, st) == cudaSuccess) {
            g_kt_ev[g_kt_n++] = {__PRETTY_FUNCTION__, g.x, st, ev};
            if (g_kt_n == 8192) coli_kt_flush();
        } else (void)cudaGetLastError();
    }
}
#endif

#endif /* COLIBRI_BACKEND_GPU_COMPAT_H */
