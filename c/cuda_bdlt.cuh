/* cuda_bdlt.cuh: a prompt's rows of a GGUF matrix on Volta (sm_70) through cuBLASLt.
 *
 * backend_cuda.cu's own f16 tiles (hcg2_dense_k) decode the weights inside the product, once every 128 rows of x, and
 * move both operands through shared memory with plain loads: sm_70 has no cp.async and no ldmatrix, and the tensor
 * cores wait. Here a matrix's rows are decoded to f16 once a call, into scratch the stream allocates and frees, x is
 * rounded to f16 once, and one GEMM (f16 operands, sums and output in fp32) does the rest.
 *
 * The operands are the tiles' own: the same decoders (bd_dec16h, bd_dec16, bdf_decode), the same rounding, the same clamp
 * to +-65504. The sums run in another order: not the same bits, no other approximation.
 *
 * The weights go a panel of outputs at a time (COLI_CUDA_BD_LT_MB of f16 rows at most), so a head of 200K outputs
 * needs no more scratch than an MLP. */
#pragma once
#include "cuda_bd.cuh"
#include "cuda_lt.cuh"
#ifdef CC_LT
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>
#define BDLT_ROWS 128      /* the fewest rows of x worth decoding a matrix for */
#define BDLT_PANEL_MB 384
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define BDLT_BODY 1
#else
#define BDLT_BODY 0
#endif
/* outputs n0 .. n0 + N - 1 as N rows of I halves; T: the ggml type, -1 where only fmt has it. A thread, 16 weights */
template <int T>
__global__ static void __launch_bounds__(256) bdlt_w_k(uint4 *__restrict__ wh, const bd_u32 *__restrict__ W, const bd_u32 *__restrict__ tab,
                                                       int fmt, int I, int rw, int n0, int N) {
    COLI_PDL_WAIT();
#if BDLT_BODY
    const bd_u32 per = (bd_u32)I / 16u, u = blockIdx.x * 256u + threadIdx.x;
    if (u >= (bd_u32)N * per) return;
    const bd_u32 n = u / per, k = (u - n * per) * 16u;
    const int t = T >= 0 ? T : fmt - 100;
    const bd_u32 *Wr = W + (size_t)((bd_u32)n0 + n) * rw;
    bd_u32 h[8];
    if (!bd_dec16h(t, Wr, k, h)) {
        float f[16];
        if (!bd_dec16(t, Wr, k, tab, f)) {
            int wv[32]; float sA, mA, sB, mB;
            bdf_decode(100 + t, Wr, k >> 5, tab, wv, sA, mA, sB, mB);
            const int hi = (k >> 4) & 1u;
            #pragma unroll
            for (int j = 0; j < 16; j++) f[j] = hi ? sB * (float)wv[16 + j] - mB : sA * (float)wv[j] - mA;
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) h[j] = bd_h2u(__floats2half2_rn(bd_hold(f[2 * j]), bd_hold(f[2 * j + 1])));
    }
    uint4 *d = wh + (size_t)u * 2;
    d[0] = make_uint4(h[0], h[1], h[2], h[3]); d[1] = make_uint4(h[4], h[5], h[6], h[7]);
#else
    (void)wh; (void)W; (void)tab; (void)fmt; (void)I; (void)rw; (void)n0; (void)N;
#endif
}
__global__ static void __launch_bounds__(256) bdlt_x_k(uint2 *__restrict__ xh, const float4 *__restrict__ x, size_t n4) {
    COLI_PDL_WAIT();
#if BDLT_BODY
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n4; i += (size_t)gridDim.x * 256) {
        const float4 v = x[i];
        xh[i] = make_uint2(bd_h2u(__floats2half2_rn(bd_hold(v.x), bd_hold(v.y))), bd_h2u(__floats2half2_rn(bd_hold(v.z), bd_hold(v.w))));
    }
#else
    (void)xh; (void)x; (void)n4;
#endif
}
static void bdlt_w_launch(uint4 *wh, const bd_u32 *W, const bd_u32 *tab, int fmt, int I, int rw, int n0, int N, cudaStream_t st) {
    const dim3 g((unsigned)(((size_t)N * (I / 16) + 255) / 256));
#define BDLT_T(T) case T: coli_launch(bdlt_w_k<T>, g, 256, 0, st, wh, W, tab, fmt, I, rw, n0, N); break;
    switch (fmt - 100) {
    BDLT_T(8) BDLT_T(12) BDLT_T(13) BDLT_T(14) BDLT_T(16) BDLT_T(17) BDLT_T(18) BDLT_T(21) BDLT_T(22) BDLT_T(23) BDLT_T(29)
    default: coli_launch(bdlt_w_k<-1>, g, 256, 0, st, wh, W, tab, fmt, I, rw, n0, N);
    }
#undef BDLT_T
}
/* A product's shape: its layouts and the heuristic's algorithm. A prompt's last chunk has any number of rows, so the
 * plans are replaced, the longest unused first. yal: the bytes y is aligned to, 256 or 16 */
struct BdltPlan { int M, N, K, ldc, yal, ok; unsigned long long used; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; };
static BdltPlan g_bdlt_p[64];
static int g_bdlt_n, g_bdlt_dev = -1;   /* cuBLASLt's handle is one device's: the first that asks */
static unsigned long long g_bdlt_clock;
static cublasLtMatmulDesc_t g_bdlt_md;
static std::mutex g_bdlt_mu;
static thread_local int g_bdlt_warm;      /* bdlt_prepare's products say nothing */
static int bdlt_ready(void) {   /* the current device is the one bdlt_prepare got the handle for */
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    return g_bdlt_dev == dev;
}
static const BdltPlan *bdlt_plan(int M, int N, int K, int ldc, int yal) {
    BdltPlan *p = nullptr;
    for (int i = 0; i < g_bdlt_n; i++) {
        BdltPlan *q = &g_bdlt_p[i];
        if (q->M == M && q->N == N && q->K == K && q->ldc == ldc && q->yal == yal) { q->used = ++g_bdlt_clock; return q->ok ? q : nullptr; }
        if (!p || q->used < p->used) p = q;
    }
    if (g_bdlt_n < 64) p = &g_bdlt_p[g_bdlt_n++];
    else { if (p->la) g_lt.ml_destroy(p->la); if (p->lb) g_lt.ml_destroy(p->lb); if (p->lc) g_lt.ml_destroy(p->lc); }
    *p = BdltPlan{M, N, K, ldc, yal, 0, ++g_bdlt_clock, nullptr, nullptr, nullptr, {}};
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t res = {};
    int found = 0;
    const uint64_t ws = 0; const uint32_t al = (uint32_t)yal;
    if (g_lt.ml_create(&p->la, CUDA_R_16F, (uint64_t)K, (uint64_t)N, K) != CUBLAS_STATUS_SUCCESS ||
        g_lt.ml_create(&p->lb, CUDA_R_16F, (uint64_t)K, (uint64_t)M, K) != CUBLAS_STATUS_SUCCESS ||
        g_lt.ml_create(&p->lc, CUDA_R_32F, (uint64_t)N, (uint64_t)M, ldc) != CUBLAS_STATUS_SUCCESS ||
        g_lt.pr_create(&pref) != CUBLAS_STATUS_SUCCESS) return nullptr;
    p->ok = g_lt.pr_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) == CUBLAS_STATUS_SUCCESS &&
            g_lt.pr_set(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al, sizeof al) == CUBLAS_STATUS_SUCCESS &&
            g_lt.pr_set(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al, sizeof al) == CUBLAS_STATUS_SUCCESS &&
            g_lt.heur(g_lt.lt, g_bdlt_md, p->la, p->lb, p->lc, p->lc, pref, 1, &res, &found) == CUBLAS_STATUS_SUCCESS && found > 0;
    g_lt.pr_destroy(pref);
    if (p->ok) p->algo = res.algo;
    return p->ok ? p : nullptr;
}
/* the rows of x from which a matrix goes this way: COLI_CUDA_BD_LT, 0 never */
static int bdlt_from(void) {
    static int from = -1;
    if (from < 0) { const char *e = std::getenv("COLI_CUDA_BD_LT"); const int v = e && *e ? std::atoi(e) : BDLT_ROWS; from = v > 0 ? v : 0; }
    return from;
}
/* which way a prompt went, once each: a refusal is silent otherwise, the tiles give the same answer later */
static int bdlt_no(const char *why, int S, int I, int O) {
    static int said;
    if (!g_bdlt_warm && !said++) std::fprintf(stderr, "[CUDA] prompt GEMM on Volta: cuBLASLt not used for %d rows, %d -> %d (%s): the f16 tiles serve\n", S, I, O, why);
    return 0;
}
/* cuBLASLt's handle, on the current device, once. A module built for another compute capability (sm_61's PTX runs on
 * Volta too) has empty kernels here: never then. */
static void bdlt_open(void) {
    std::lock_guard<std::mutex> lk(g_bdlt_mu);
    if (g_bdlt_dev >= 0) return;
    int dev = 0;
    cudaFuncAttributes fa;
    const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    g_bdlt_dev = 1 << 30;   /* never */
    if (cudaGetDevice(&dev) != cudaSuccess || cudaFuncGetAttributes(&fa, bdlt_x_k) != cudaSuccess || fa.ptxVersion != 70 ||
        !cc_lt_load() || g_lt.md_create(&g_bdlt_md, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
        g_lt.md_set(g_bdlt_md, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof opT) != CUBLAS_STATUS_SUCCESS ||
        g_lt.md_set(g_bdlt_md, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof opN) != CUBLAS_STATUS_SUCCESS) { (void)cudaGetLastError(); return; }
    g_bdlt_dev = dev;
}
/* The scratch stays in the device's pool from one matrix to the next where the card has room for it: past the pool's
 * threshold (backend_cuda.cu: 64 MiB) every synchronization gives it back and the next matrix asks the driver again */
static void bdlt_keep(size_t scr) {
    static size_t kept;
    if (g_bdlt_warm || scr <= kept) return;   /* at an upload the card is still filling */
    kept = scr;
    int dev = 0; size_t fr = 0, tot = 0; uint64_t now = 0; cudaMemPool_t pool;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > ((size_t)2 << 30) &&
        cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &now) == cudaSuccess && now < scr + (64ull << 20)) {
        uint64_t want = scr + (64ull << 20);
        (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &want);
    }
    (void)cudaGetLastError();
}
/* the outputs of a call's product: O, or what COLI_CUDA_BD_LT_MB holds of a larger matrix's f16 rows */
static int bdlt_panel(int I, int O) {
    static const size_t cap = [] { const char *e = std::getenv("COLI_CUDA_BD_LT_MB"); const int v = e && *e ? std::atoi(e) : 0; return (size_t)(v > 0 ? v : BDLT_PANEL_MB) << 20; }();
    const size_t row = (size_t)I * 2;
    if (row * O <= cap) return O;
    const int P = (int)(cap / row) / 64 * 64;
    return P < 64 ? 64 : P;
}
/* y (S rows of O) = x (S rows of I) W^T. 1 launched, 0 not taken or refused (the caller's tiles write y then) */
static int bdlt_launch(float *y, const float *x, const bd_u32 *W, const bd_u32 *tab, int fmt, int I, int O, int rw, int S, cudaStream_t st) {
    if (I < 256 || I % 16 || O < 64 || S < 1 || (((uintptr_t)x | (uintptr_t)y) & 15)) return 0;
    std::lock_guard<std::mutex> lk(g_bdlt_mu);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return 0; }
    if (!bdlt_ready()) return bdlt_no("no handle", S, I, O);
    const size_t row = (size_t)I * 2;
    const int P = bdlt_panel(I, O);
    const int last = O % P, yal = ((uintptr_t)y & 255) || P % 64 ? 16 : 256;
    const BdltPlan *full = bdlt_plan(S, P, I, O, yal), *tail = last ? bdlt_plan(S, last, I, O, yal) : full;
    if (!full || !tail) return bdlt_no("no algorithm", S, I, O);
    const size_t xb = (row * S + 255) / 256 * 256, n4 = (size_t)S * I / 4;
    void *scr = nullptr;
    bdlt_keep(xb + row * P);
    if (cudaMallocAsync(&scr, xb + row * P, st) != cudaSuccess) { (void)cudaGetLastError(); return bdlt_no("no scratch", S, I, O); }
    uint4 *wh = reinterpret_cast<uint4 *>((char *)scr + xb);
    coli_launch(bdlt_x_k, dim3((unsigned)std::min<size_t>((n4 + 255) / 256, 1 << 20)), 256, 0, st, (uint2 *)scr, (const float4 *)x, n4);
    int ok = 1;
    for (int n0 = 0; ok && n0 < O; n0 += P) {
        const int N = O - n0 < P ? O - n0 : P;
        const BdltPlan *p = N == P ? full : tail;
        const float one = 1.f, zero = 0.f;
        bdlt_w_launch(wh, W, tab, fmt, I, rw, n0, N, st);
        ok = g_lt.matmul(g_lt.lt, g_bdlt_md, &one, wh, p->la, scr, p->lb, &zero, y + n0, p->lc, y + n0, p->lc, &p->algo, nullptr, 0, st) ==
             CUBLAS_STATUS_SUCCESS;
    }
    ok = cudaGetLastError() == cudaSuccess && ok;
    (void)cudaFreeAsync(scr, st);
    if (!ok) return bdlt_no("the product failed", S, I, O);
    static int said;
    if (!g_bdlt_warm && !said++) std::fprintf(stderr, "[CUDA] prompt GEMM on Volta: the weights to f16, then cuBLASLt, from %d rows of x (COLI_CUDA_BD_LT)\n", bdlt_from());
    return 1;
}
/* A matrix of a new type or shape, at its upload: its products once, outside every frame. A frame of a hybrid layer holds
 * a kernel that waits for the host (cc_wait_host), and the runtime loads a kernel's code at its first launch, which waits
 * for that one: 30 s, until it gives up. The scratch's memory doesn't: the pool may grow inside a frame. */
static void bdlt_prepare(const bd_u32 *W, const bd_u32 *tab, int fmt, int I, int O, int rw) {
    static std::mutex mu;
    static std::vector<std::array<int, 3>> seen;
    bdlt_open();
    if (!bdlt_ready() || I < 256 || I % 16 || O < 64) return;
    std::lock_guard<std::mutex> lk(mu);
    for (const auto &s : seen) if (s[0] == fmt && s[1] == I && s[2] == O) return;
    seen.push_back({fmt, I, O});
    const int P = bdlt_panel(I, O), M = 1024;
    char *b = nullptr;
    if (cudaMalloc(&b, (size_t)M * I * 4 + (size_t)M * P * 4 + 16) == cudaSuccess) {
        float *y = (float *)(b + (size_t)M * I * 4);
        (void)cudaMemset(b, 0, (size_t)M * I * 4);
        g_bdlt_warm = 1;
        for (int N : {P, O % P}) for (int S : {bdlt_from() < M ? bdlt_from() : M, 333, M}) for (int off : {0, 4})
            if (N >= 64) (void)bdlt_launch(y + off, (const float *)b, W, tab, fmt, I, N, rw, S, 0);
        g_bdlt_warm = 0;
        (void)cudaDeviceSynchronize();
        cudaFree(b);
    }
    (void)cudaGetLastError();
}
#endif
