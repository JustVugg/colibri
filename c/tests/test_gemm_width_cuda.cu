/* A prompt product's row (coli_cuda_tensor_gemm_async past GEMV_I8_MAX_S rows: hcg_dense_k for int8
 * rows, hcm_gemm for a GGUF's Q8_0) has the same bits in a chunk of any width: rows 0..S-1 of an
 * S-row call against the same rows of one 2048-row call, S = 9..2048, at the Qwen4-35B-A3B and
 * Qwen3.8 trunk shapes. The K split used to follow the chunk's blocks, so a 37-row tail summed
 * differently from a 512-row chunk (after basalt ed5110415b, #132). FULL=1: every S (default: 9..80,
 * then every 17th and the tile edges; QUICK=1: 9, 37, 64, 65, 235, 512, 513, 2048 for compute-sanitizer).
 * BENCH=1: times at 9, 37, 64, 235, 512 and 2048 rows.
 * Build from c/: make gemm-width-test (or nvcc -O3 -std=c++17 -arch=native tests/test_gemm_width_cuda.cu). */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include "../backend_cuda.cu"

static int fails;
static const int SMAX = 2048;

__global__ static void gw_diff_k(const float *a, const float *b, size_t n, unsigned long long *bad) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && __float_as_uint(a[i]) != __float_as_uint(b[i])) atomicAdd(bad, 1ULL);
}

static float bench(ColiCudaTensor *t, float *yd, const float *xd, int S) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e30f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(e0);
        for (int k = 0; k < 20; k++) coli_cuda_tensor_gemm_async(t, yd, xd, S, NULL);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return best * 1000.f / 20;
}

static void check(int fmt, int I, int O, const char *what, const float *xd, int full, int quick, int benchmark) {
    size_t rb = fmt == 1 ? (size_t)I : (size_t)I / 32 * 34;   /* Q8_0: an f16 scale and 32 int8 a block */
    uint8_t *w = (uint8_t *)malloc((size_t)O * rb);
    float *sc = (float *)malloc((size_t)O * 4);
    for (size_t i = 0; i < (size_t)O * rb; i++) w[i] = (uint8_t)(rand() % 255 - 127);
    if (fmt == 108)
        for (size_t b = 0; b < (size_t)O * rb; b += 34) { uint16_t h = (uint16_t)(0x1800 + rand() % 0x400); memcpy(w + b, &h, 2); }
    for (int o = 0; o < O; o++) sc[o] = 0.001f + (rand() % 100) * 1e-5f;
    ColiCudaTensor *t = NULL;
    if (!coli_cuda_tensor_upload(&t, w, fmt == 1 ? sc : NULL, fmt, I, O, 0)) { printf("FAIL upload fmt %d %d x %d\n", fmt, O, I); fails++; free(w); free(sc); return; }
    float *ref, *yd;
    unsigned long long *bad, nbad = 0;
    cudaMalloc(&ref, (size_t)SMAX * O * 4); cudaMalloc(&yd, (size_t)SMAX * O * 4); cudaMalloc(&bad, 8);
    int ok = coli_cuda_tensor_gemm_async(t, ref, xd, SMAX, NULL) && cudaDeviceSynchronize() == cudaSuccess;
    int first = 0, nS = 0, nbadS = 0;
    for (int S = 9; ok && S <= SMAX; S++) {
        if (quick ? !(S == 9 || S == 37 || S == 64 || S == 65 || S == 235 || S == 512 || S == 513 || S == SMAX)
                  : !full && !(S <= 80 || S % 17 == 0 || S % 64 <= 1 || S % 64 == 63 || S == 235 || S == SMAX)) continue;
        cudaMemset(bad, 0, 8);
        ok = coli_cuda_tensor_gemm_async(t, yd, xd, S, NULL);
        const size_t n = (size_t)S * O;
        gw_diff_k<<<(unsigned)((n + 255) / 256), 256>>>(yd, ref, n, bad);
        ok = ok && cudaMemcpy(&nbad, bad, 8, cudaMemcpyDeviceToHost) == cudaSuccess;
        nS++;
        if (nbad) { nbadS++; if (!first) first = S; }
    }
    if (!ok) { printf("FAIL %-22s fmt %3d [%5d x %5d]: a launch failed (%s)\n", what, fmt, O, I, cudaGetErrorString(cudaGetLastError())); fails++; }
    else if (nbadS) { printf("FAIL %-22s fmt %3d [%5d x %5d]: %d of %d widths differ from the 2048-row call (first S=%d)\n", what, fmt, O, I, nbadS, nS, first); fails++; }
    else printf("ok   %-22s fmt %3d [%5d x %5d]: %d widths, every row the 2048-row call's bits\n", what, fmt, O, I, nS);
    if (benchmark && ok) {
        static const int bs[] = {9, 37, 64, 235, 512, 2048};
        printf("     us:");
        for (int S : bs) printf(" S=%d %.1f", S, bench(t, yd, xd, S));
        printf("\n");
    }
    cudaFree(ref); cudaFree(yd); cudaFree(bad); coli_cuda_tensor_free(t);
    free(w); free(sc);
}

int main(void) {
    int devs[1] = {0};
    if (!coli_cuda_init(devs, 1)) { printf("SKIP: no CUDA device\n"); return 0; }
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("%s, sm_%d%d, %d SMs\n", p.name, p.major, p.minor, p.multiProcessorCount);
    const int full = getenv("FULL") && *getenv("FULL") == '1', quick = getenv("QUICK") && *getenv("QUICK") == '1',
              benchmark = getenv("BENCH") && *getenv("BENCH") == '1';
    const struct { int I, O; const char *what; } shapes[] = {
        {8192, 256, "hc read (Qwen4)"}, {10240, 320, "hc read (Qwen3.8)"}, {256, 8192, "hc up"},
        {2048, 8192, "q+gate, dn qkv"}, {2048, 512, "k/v, PLE k/v"}, {4096, 2048, "o, dn out"},
        {2048, 4096, "dn z"}, {2048, 64, "dn b/a"}, {512, 2048, "shared down"},
    };
    const int IMAX = 10240;
    float *x = (float *)malloc((size_t)SMAX * IMAX * 4), *xd;
    srand(7);
    for (size_t i = 0; i < (size_t)SMAX * IMAX; i++) x[i] = (rand() / (float)RAND_MAX - .5f) * 2.f;
    cudaMalloc(&xd, (size_t)SMAX * IMAX * 4);
    cudaMemcpy(xd, x, (size_t)SMAX * IMAX * 4, cudaMemcpyHostToDevice);
    for (int fmt : {1, 108})
        for (const auto &s : shapes) check(fmt, s.I, s.O, s.what, xd, full, quick, benchmark);
    cudaFree(xd); free(x);
    if (fails) { printf("test_gemm_width_cuda: %d failure(s)\n", fails); return 1; }
    printf("OK test_gemm_width_cuda: a prompt row's bits do not depend on its chunk's width\n");
    return 0;
}
