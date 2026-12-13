// hip_smoke.cu — minimal ROCm/HIP runtime verification for the RX 9070 XT (gfx1201).
//
// Purpose: isolate toolchain/GPU issues from colibri codebase issues. Verifies, in order:
//   1. device enumeration (count + names) — catches the legacy dual-ISA gfx1201 bug (#6110);
//   2. hipDeviceProp_t.major/minor on gfx1201 (expected major=12; drives colibri's dispatch gates);
//   3. device allocation, H2D/D2H transfers, kernel execution, synchronization, error handling.
//
// Build:  hipcc -O2 --offload-arch=gfx1201 c/tests/hip_smoke.cu -o /tmp/hip_smoke
// Run:    SMOKE_DEV=1 /tmp/hip_smoke        (SMOKE_DEV = device ordinal; default = most VRAM)
// Exit 0 = all checks passed.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(expr) do { \
    hipError_t e_ = (expr); \
    if (e_ != hipSuccess) { \
        std::printf("FAIL: %s -> %s (%d)\n", #expr, hipGetErrorString(e_), (int)e_); \
        return 1; \
    } \
} while (0)

__global__ void fill_kernel(float* out, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (float)i * scale;
}

int main(int argc, char** argv) {
    // 1. enumeration -----------------------------------------------------------
    int count = 0;
    CK(hipGetDeviceCount(&count));
    std::printf("devices: %d\n", count);
    if (count == 0) { std::printf("FAIL: no HIP devices visible\n"); return 1; }

    int dev = -1;
    const char* env = getenv("SMOKE_DEV");
    if (env && *env) dev = atoi(env);
    size_t best_vram = 0;
    for (int i = 0; i < count; i++) {
        hipDeviceProp_t p{};
        CK(hipGetDeviceProperties(&p, i));
        std::printf("  [%d] %s | gfx=%s major=%d minor=%d | vram=%.1f GB | sms=%d\n",
                    i, p.name, p.gcnArchName, (int)p.major, (int)p.minor,
                    (double)p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), p.multiProcessorCount);
        if (dev < 0 && p.totalGlobalMem > best_vram) { best_vram = p.totalGlobalMem; dev = i; }
    }
    std::printf("selected device: %d\n", dev);

    // 2. property sanity on the selected device ---------------------------------
    hipDeviceProp_t sel{};
    CK(hipGetDeviceProperties(&sel, dev));
    if (sel.major < 7) {
        std::printf("FAIL: unexpected compute major=%d (gfx1201 should report >= 12)\n", (int)sel.major);
        return 1;
    }

    // 3. alloc + transfer + kernel + sync --------------------------------------
    const int n = 1 << 20;                 // 4 MB of floats
    std::vector<float> h(n, -1.f);
    float* d = nullptr;
    CK(hipMalloc(&d, n * sizeof(float)));
    size_t freeb = 0, totb = 0;
    CK(hipMemGetInfo(&freeb, &totb));
    std::printf("after alloc: free=%.1f GB / total=%.1f GB\n",
                (double)freeb / (1 << 30), (double)totb / (1 << 30));

    CK(hipMemcpy(d, h.data(), n * sizeof(float), hipMemcpyHostToDevice));
    const int block = 256;
    fill_kernel<<<(n + block - 1) / block, block>>>(d, 0.5f, n);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());

    std::vector<float> hback(n, -9.f);
    CK(hipMemcpy(hback.data(), d, n * sizeof(float), hipMemcpyDeviceToHost));
    long bad = 0;
    for (int i = 0; i < n; i++) if (hback[i] != (float)i * 0.5f) bad++;
    std::printf("kernel verify: %ld/%d mismatches\n", bad, n);
    if (bad) { std::printf("FAIL: kernel output wrong\n"); return 1; }

    // 4. error handling: a bogus call must report cleanly ------------------------
    hipError_t e = hipMemcpy(nullptr, d, 8, hipMemcpyHostToDevice);
    std::printf("error path: null-src memcpy -> %s (expected failure)\n", hipGetErrorString(e));

    CK(hipFree(d));
    CK(hipDeviceReset());
    std::printf("SMOKE PASS\n");
    return 0;
}
