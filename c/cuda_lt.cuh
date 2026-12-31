/* cuda_lt.cuh: cuBLASLt for the chain, loaded at run time (dlopen, no link dependency), as the reference engine
 * loads it. Linux CUDA builds with cuBLAS's headers only (CC_LT): elsewhere the ops that would use it say "not taken" and their
 * callers keep their own kernels. g_lt: the library's entry points and its handle; cc_lt_load: once, outside a
 * frame, 1 when ready. CcLtPlan: one GEMM shape's descriptors and the heuristic's algorithm. */
#pragma once
#if !defined(_WIN32) && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && defined(__has_include)
#if __has_include(<cublasLt.h>)   /* a toolkit without cuBLAS's headers (the compiler alone): no CC_LT */
#define CC_LT_HAVE 1
#endif
#endif
#ifdef CC_LT_HAVE
#include <cublasLt.h>   /* its types alone */
#include <dlfcn.h>
#define CC_LT 1
struct CcLtPlan { int M, N, K, ok; cublasLtMatmulDesc_t md; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; };
static struct {
    int state;   /* 0 not tried, 1 ready, -1 none */
    cublasLtHandle_t lt;
    decltype(&cublasLtCreate) create;
    decltype(&cublasLtMatmulDescCreate) md_create;
    decltype(&cublasLtMatmulDescSetAttribute) md_set;
    decltype(&cublasLtMatrixLayoutCreate) ml_create;
    decltype(&cublasLtMatrixLayoutDestroy) ml_destroy;
    decltype(&cublasLtMatmulPreferenceCreate) pr_create;
    decltype(&cublasLtMatmulPreferenceSetAttribute) pr_set;
    decltype(&cublasLtMatmulPreferenceDestroy) pr_destroy;
    decltype(&cublasLtMatmulAlgoGetHeuristic) heur;
    decltype(&cublasLtMatmul) matmul;
} g_lt;
static int cc_lt_load(void) {
    if (g_lt.state) return g_lt.state > 0;
    g_lt.state = -1;
    void *so = dlopen("libcublasLt.so.13", RTLD_NOW | RTLD_LOCAL);
    if (!so) so = dlopen("libcublasLt.so.12", RTLD_NOW | RTLD_LOCAL);
    if (!so) so = dlopen("libcublasLt.so", RTLD_NOW | RTLD_LOCAL);
    if (!so) return 0;
#define CC_LT_SYM(f, n) if (!(*(void **)&g_lt.f = dlsym(so, n))) return 0
    CC_LT_SYM(create, "cublasLtCreate"); CC_LT_SYM(md_create, "cublasLtMatmulDescCreate");
    CC_LT_SYM(md_set, "cublasLtMatmulDescSetAttribute"); CC_LT_SYM(ml_create, "cublasLtMatrixLayoutCreate");
    CC_LT_SYM(pr_create, "cublasLtMatmulPreferenceCreate"); CC_LT_SYM(pr_set, "cublasLtMatmulPreferenceSetAttribute");
    CC_LT_SYM(pr_destroy, "cublasLtMatmulPreferenceDestroy"); CC_LT_SYM(heur, "cublasLtMatmulAlgoGetHeuristic");
    CC_LT_SYM(matmul, "cublasLtMatmul"); CC_LT_SYM(ml_destroy, "cublasLtMatrixLayoutDestroy");
#undef CC_LT_SYM
    if (g_lt.create(&g_lt.lt) != CUBLAS_STATUS_SUCCESS) return 0;
    g_lt.state = 1;
    return 1;
}
#endif
