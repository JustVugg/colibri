/* cuda_bdrp.cuh's copies in the chain's frames: a decode step's products of IQ matrices, the first of each
 * recorded behind a kernel that waits for the host (cc_wait_host, a hybrid layer's), whose word comes only once the
 * frame is recorded. An allocation or a wait of the backend's inside the frame would stand until that kernel gives up.
 * On an sm_70 device:
 *   nvcc -O2 -std=c++17 -arch=sm_70 backend_cuda.o cuda_chain.o tests/test_cuda_bdrp_frame.cu $(ANS_NVCC_LIBS) -o tests/test_cuda_bdrp_frame */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <cuda_runtime.h>
#include "../backend_cuda.h"
#include "../cuda_chain.h"
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int fails;
static void ck(int ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); fails += !ok; }
int main(void) {
    int dev = 0, major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess || major != 7 || minor != 0) { printf("no sm_70 device: nothing run\n"); return 0; }
    const ColiCudaChainOps *T = coli_cuda_init(&dev, 1) ? coli_cuda_chain_ops() : nullptr;
    if (!T || !T->init(0)) { printf("FAIL: no chain\n"); return 1; }
    enum { N = 4, I = 4096, O = 16384, S = 1 };
    setenv("COLI_CUDA_BD_RP_FREE_GB", "1", 0);
    std::vector<unsigned char> f((size_t)O * (I / 256) * 66);   /* IQ2_XXS: a half's scale, then 64 bytes of codes */
    unsigned long long s = 0x9e3779b97f4a7c15ull;
    for (unsigned char &b : f) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; b = (unsigned char)(s >> 24); }
    for (size_t k = 0; k < f.size(); k += 66) { f[k] = 0; f[k + 1] = 0x1c; }
    ColiCudaTensor *t[N] = {};
    int ok = 1;
    for (int k = 0; k < N; k++) ok = ok && coli_cuda_tensor_upload(&t[k], f.data(), NULL, 116, I, O, 0);
    ck(ok, "the matrices resident");
    CcBuf *x = T->buf((size_t)S * I * 4, CC_DEV), *y = T->buf((size_t)N * S * O * 4, CC_DEV), *w = T->buf(64, CC_UP);
    std::vector<float> xs((size_t)S * I), first((size_t)N * S * O), y1(first.size());
    for (float &v : xs) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; v = (float)((s >> 11) % 20001) / 10000.f - 1.f; }
    volatile unsigned *hw = (volatile unsigned *)T->ptr(w);
    ok = ok && x && y && w && T->begin() && T->write(x, 0, xs.data(), xs.size() * 4) && T->submit(1);
    size_t free0 = 0, free1 = 0, tot = 0;
    (void)cudaMemGetInfo(&free0, &tot);
    for (unsigned r = 1; ok && r <= 4; r++) {
        const double t0 = now();
        ok = T->begin() && T->wait_host(w, 0, r);
        for (int k = 0; ok && k < N; k++) ok = T->matmul(t[k], x, 0, y, (size_t)k * S * O, S);
        ok = ok && T->submit(0);
        const double rec = now() - t0;
        hw[0] = r;
        __sync_synchronize();
        ok = T->finish() && ok && T->read(y, 0, (r == 1 ? first : y1).data(), first.size() * 4);
        char m[160]; snprintf(m, sizeof m, "frame %u: recorded in %.1f ms with its first kernel waiting", r, rec * 1e3);
        ck(ok && rec < 5, m);
        if (r > 1) ck(!memcmp(first.data(), y1.data(), first.size() * 4), "the first frame's bits");
        if (r == 1) {   /* the wait for the first frame's end makes the copies: the other frames go over them */
            (void)cudaMemGetInfo(&free1, &tot);
            ck(free0 >= free1 + (size_t)N * f.size(), "the copies made after the first frame");
        }
    }
    ck(ok && !T->lost(), "no frame lost");
    printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
