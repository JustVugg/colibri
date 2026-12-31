/* cuda_bdlt.cuh's products in the chain's frames: a prompt chunk's rows of GGUF matrices, the first of their shape
 * recorded behind a kernel that waits for the host (cc_wait_host, a hybrid layer's), whose word comes only once the
 * frame is recorded. An allocation, a wait or a kernel's first loading that waits for the device inside the frame would
 * stand until that kernel gives up: bdlt_prepare's products at the upload are there for that.
 * On an sm_70 device:
 *   nvcc -O2 -std=c++17 -arch=sm_70 backend_cuda.o cuda_chain.o tests/test_cuda_bdlt_frame.cu $(ANS_NVCC_LIBS) -o tests/test_cuda_bdlt_frame */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <unistd.h>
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
    enum { N = 2, I = 4096, O = 16384, SM = 777, NS = 4 };
    const int rows[NS] = {512, 128, 200, SM};
    FILE *log = tmpfile();   /* the backend's word on the way a prompt went */
    const int err = dup(2);
    if (log) dup2(fileno(log), 2);
    std::vector<unsigned char> f((size_t)O * (I / 256) * 66);   /* IQ2_XXS: a half's scale, then 64 bytes of codes */
    unsigned long long s = 0x9e3779b97f4a7c15ull;
    for (unsigned char &b : f) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; b = (unsigned char)(s >> 24); }
    for (size_t k = 0; k < f.size(); k += 66) { f[k] = 0; f[k + 1] = 0x1c; }
    ColiCudaTensor *t[N] = {};
    int ok = 1;
    for (int k = 0; k < N; k++) ok = ok && coli_cuda_tensor_upload(&t[k], f.data(), NULL, 116, I, O, 0);
    ck(ok, "the matrices resident");
    CcBuf *x = T->buf((size_t)SM * I * 4, CC_DEV), *y = T->buf(((size_t)N * SM * O + 4) * 4, CC_DEV), *w = T->buf(64, CC_UP);
    std::vector<float> xs((size_t)SM * I), first[NS], y1;
    for (float &v : xs) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; v = (float)((s >> 11) % 20001) / 10000.f - 1.f; }
    volatile unsigned *hw = (volatile unsigned *)T->ptr(w);
    ok = ok && x && y && w && T->begin() && T->write(x, 0, xs.data(), xs.size() * 4) && T->submit(1);
    for (unsigned r = 1; ok && r <= 3 * NS; r++) {
        const int j = (int)(r - 1) % NS, S = rows[j];
        cudaMemPool_t pool; uint64_t none = 0;   /* the last round as on a full card: the scratch asked of the driver inside each frame */
        if (r == 2 * NS + 1) ck(cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess && cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &none) == cudaSuccess &&
                                cudaMemPoolTrimTo(pool, 0) == cudaSuccess, "the pool's memory given back");
        std::vector<float> &to = r <= NS ? first[j] : y1;
        to.assign((size_t)N * S * O + 4, 0.f);
        const double t0 = now();
        ok = T->begin() && T->wait_host(w, 0, r);
        for (int k = 0; ok && k < N; k++) ok = T->matmul(t[k], x, 0, y, (size_t)k * ((size_t)S * O + 4), S);   /* the second on 16 bytes */
        ok = ok && T->submit(0);
        const double rec = now() - t0;
        hw[0] = r;
        __sync_synchronize();
        ok = T->finish() && ok && T->read(y, 0, to.data(), to.size() * 4);
        char m[160]; snprintf(m, sizeof m, "frame %u, %d rows: recorded in %.1f ms with its first kernel waiting", r, S, rec * 1e3);
        ck(ok && rec < 5, m);
        for (int k = 0; k < N; k++) {   /* one matrix twice: between the two copies' 4 floats nothing is written */
            const float *a = to.data() + (size_t)k * ((size_t)S * O + 4), *b = r <= NS ? first[j].data() : first[j].data() + (size_t)k * ((size_t)S * O + 4);
            ck(!memcmp(a, b, (size_t)S * O * 4), "the first product's bits");
        }
    }
    ok = ok && T->begin();
    ck(ok && T->matmul_glu(t[0], t[1], x, y, 512) == -1, "a gate and up of a prompt's rows left to two products");
    ok = ok && T->submit(1);
    fflush(stderr); dup2(err, 2);
    char said[4096] = {};
    if (log) { rewind(log); said[fread(said, 1, sizeof said - 1, log)] = 0; fputs(said, stdout); }
    ck(strstr(said, "then cuBLASLt") && !strstr(said, "cuBLASLt not used"), "the products went through cuBLASLt");
    ck(ok && !T->lost(), "no frame lost");
    printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
