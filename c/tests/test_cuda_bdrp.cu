/* cuda_bdrp.cuh, the IQ types' GEMV on Volta over its own form of the weights.
 *   - on the host, no device needed: random blocks through bdrp_block, bdrp_store, bdrp_fetch and bdrp_decode (the
 *     kernels' own code) against the CPU's dequantized rows, every weight's float;
 *   - on an sm_70 device: 1 to 8 rows of x, each output the bits of bd_gemv_i8_k's.
 * BENCH=dir times both on the matrices dir/list names ("file type I O" a line, the file's rows as the GGUF has them).
 * Build from c/ (tests/cuda_bd_ref.c with a C compiler):
 *   nvcc -O2 -std=c++17 -arch=sm_70 tests/test_cuda_bdrp.cu tests/cuda_bd_ref.o -o tests/test_cuda_bdrp */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <algorithm>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include "../backend_gpu_compat.h"
#include "../cuda_bd.cuh"
#include "../cuda_bdrp.cuh"

extern "C" {
int ref_dequant(int t, const uint8_t *row, float *out, int n);
long ref_row_bytes(int t, int n);
const char *ref_name(int t);
}
static int fails;
static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (unsigned)(g_rng >> 11); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static const int TYPES[6] = {16, 17, 18, 21, 22, 29};

static void random_rows(int t, uint8_t *p, size_t bytes) {
    for (size_t i = 0; i < bytes; i++) p[i] = (uint8_t)rnd();
    for (size_t b = 0; b + BD_BYTES[t] <= bytes; b += BD_BYTES[t]) {   /* the block's scale: an f16 of 2^-6 .. 2^-4, any mantissa */
        const unsigned e = (0x24u + rnd() % 3u) & 0xffu, m = rnd() & 0xffu;
        if (t == 29) for (int k = 0; k < 4; k++) { uint8_t &h = p[b + 49 + 2 * k]; h = (uint8_t)((h & 15) | ((((e << 8 | m) >> (4 * k)) & 15u) << 4)); }
        else { p[b] = (uint8_t)m; p[b + 1] = (uint8_t)e; }
    }
}
static std::vector<uint32_t> g_bd(BDT_CU_WORDS), g_rp(BDRP_TAB_WORDS);

template <int T> static void host_check(void) {
    const int I = 6656, O = 48, steps = I / 32, rw = bdrp_row_words(T, I);
    const size_t rb = (size_t)ref_row_bytes(T, I);
    std::vector<uint8_t> f(rb * O);
    std::vector<uint32_t> r((size_t)rw * O + 4);
    std::vector<float> want(I);
    long bad = 0;
    random_rows(T, f.data(), f.size());
    uint32_t *R = (uint32_t *)(((uintptr_t)r.data() + 15) & ~(uintptr_t)15);
    for (int o = 0; o < O; o++) {
        for (int b = 0; b < I / 256; b++) {
            bd_u32 w[8][4], h[4], d16;
            bdrp_block(T, f.data() + rb * o + (size_t)b * BD_BYTES[T], g_bd.data(), w, h, &d16);
            const float d = __half2float(__ushort_as_half((unsigned short)d16)) * bdrp_dmul(T);
            memcpy(&h[0], &d, 4);
            bdrp_store(T, R + (size_t)o * rw, steps, b, w, h);
        }
        if (ref_dequant(T, f.data() + rb * o, want.data(), I)) { printf("FAIL %s: no reference\n", ref_name(T)); fails++; return; }
        for (int q = 0; q < steps; q++) {
            int w[8]; float c0, c1;
            bdrp_decode<T>(bdrp_fetch<T>(R + (size_t)o * rw, steps, q), q, g_rp.data() + bdrp_tab_base(T), w, c0, c1);
            for (int j = 0; j < 32; j++) {
                const float v = (float)(int8_t)(w[j >> 2] >> (8 * (j & 3))) * (bdrp_two(T) && j >= 16 ? c1 : c0);
                if (v != want[32 * q + j] && !bad++) printf("  %s row %d weight %d: %.9g, the CPU's %.9g\n", ref_name(T), o, 32 * q + j, v, want[32 * q + j]);
            }
        }
    }
    printf("%s host %-8s %d weights, %ld differ, %.4f bits a weight\n", bad ? "FAIL" : "ok  ", ref_name(T), I * O, bad, rw * 32.0 / I);
    fails += bad != 0;
}

struct Mat { int t, I, O, rw; bd_u32 *w, *rp; };
static const bd_u32 *g_tab, *g_rtab;
static int g_sms; static size_t g_smem;
static bool ck(cudaError_t e, const char *w) { if (e == cudaSuccess) return true; printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); fails++; return false; }
static bool mat_up(Mat &m, const uint8_t *file) {
    const size_t rb = (size_t)ref_row_bytes(m.t, m.I);
    m.rw = (int)((rb + 3) / 4);
    std::vector<uint8_t> p((size_t)m.rw * 4 * m.O, 0);
    for (int o = 0; o < m.O; o++) memcpy(p.data() + (size_t)o * m.rw * 4, file + rb * o, rb);
    const size_t n = (size_t)m.O * (m.I / 256);
    if (!ck(cudaMalloc(&m.w, p.size()), "malloc") || !ck(cudaMalloc(&m.rp, (size_t)bdrp_row_words(m.t, m.I) * 4 * m.O), "malloc")) return false;
    cudaMemcpy(m.w, p.data(), p.size(), cudaMemcpyHostToDevice);
    coli_launch(bdrp_make_k, dim3((unsigned)std::min<size_t>((n + 255) / 256, 1 << 20)), 256, 0, (cudaStream_t)0, m.rp, (const bd_u32 *)m.w, g_tab, m.t, (int)BD_BYTES[m.t], m.I, m.O, m.rw);
    return ck(cudaDeviceSynchronize(), "the copy");
}
static int run(const Mat &m, int rp, float *y, const float *x, int S) {
    return rp ? bdrp_launch(y, x, m.rp, g_rtab, 100 + m.t, m.I, m.O, S, g_sms, g_smem, 0)
              : bd_gemv_launch(y, x, m.w, g_tab, 100 + m.t, m.I, m.O, m.rw, S, g_smem, 0, 0);
}
static void bits(const Mat &m, const float *x, float *y) {
    std::vector<float> a((size_t)8 * m.O), b((size_t)8 * m.O);
    for (int s = 0; s < 8; s++) if (!run(m, 0, y + (size_t)s * m.O, x + (size_t)s * m.I, 1)) { printf("FAIL %s: no GEMV\n", ref_name(m.t)); fails++; return; }
    if (!ck(cudaDeviceSynchronize(), "the GEMV")) return;
    cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost);
    for (int k = 0; k < 9; k++) {   /* one row with x quantized in the block and before it, then 2 to 8 */
        const int S = k < 2 ? 1 : k;
        g_bdrp_xg = k == 1;
        cudaMemset(y, 0xff, b.size() * 4);
        const int took = run(m, 1, y, x, S);
        if (!ck(cudaDeviceSynchronize(), "cuda_bdrp")) return;
        cudaMemcpy(b.data(), y, b.size() * 4, cudaMemcpyDeviceToHost);
        long bad = 0; int fin = 1;
        for (size_t i = 0; i < (size_t)S * m.O; i++) { bad += memcmp(&a[i], &b[i], 4) != 0; fin &= std::isfinite(a[i]); }
        if (!took || bad || !fin) { printf("FAIL %s [%d x %d] %d rows%s: %s, %ld of %zu differ\n", ref_name(m.t), m.O, m.I, S, k == 1 ? " (x before)" : "", took ? "ran" : "not taken", bad, (size_t)S * m.O); fails++; }
    }
    g_bdrp_xg = -1;
    printf("     device %-8s [%d x %d] 1 to 8 rows against the GEMV's bits: done\n", ref_name(m.t), m.O, m.I);
}
/* microseconds a launch, the median of five rounds of n launches, the arms in turn */
static void times(const Mat &m, const float *x, float *y) {
    const double gw = (double)m.I * m.O / 1e9;
    printf("%-8s %6d x %-5d", ref_name(m.t), m.O, m.I);
    for (int S = 1; S <= 8; S *= 2) {
        const int arms = S == 1 ? 3 : 2, n = 24 / S < 8 ? 8 : 24 / S;
        std::vector<double> u[3];
        for (int r = 0; r < 6; r++) for (int a = 0; a < arms; a++) {   /* the GEMV, the copy; S 1: with x quantized before the blocks too */
            g_bdrp_xg = a == 2;
            cudaDeviceSynchronize();
            const double t0 = now();
            for (int i = 0; i < n; i++) run(m, a > 0, y, x, S);
            if (!ck(cudaDeviceSynchronize(), "timing")) return;
            if (r) u[a].push_back((now() - t0) / n * 1e6);
        }
        g_bdrp_xg = -1;
        printf(" | S%d", S);
        for (int a = 0; a < arms; a++) { std::sort(u[a].begin(), u[a].end()); printf(" %.1f", u[a][2]); }
        if (S == 1) printf(" (%.2f -> %.2f Tw/s)", gw / u[0][2] * 1e3, gw / std::min(u[1][2], u[2][2]) * 1e3);
    }
    printf("\n"); fflush(stdout);
}

int main(void) {
    bd_cu_tab_fill(g_bd.data()); bdrp_tab_fill(g_rp.data(), g_bd.data());
    host_check<16>(); host_check<17>(); host_check<18>(); host_check<21>(); host_check<22>(); host_check<29>();
    int n = 0, major = 0, minor = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1 || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess || major != 7 || minor != 0) {
        printf("no sm_70 device: the host's checks alone\n%s\n", fails ? "FAILED" : "all ok");
        return fails != 0;
    }
    int sm = 0; cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0); cudaDeviceGetAttribute(&sm, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    g_smem = (size_t)sm;
    bd_u32 *p = nullptr, *q = nullptr;
    cudaMalloc(&p, g_bd.size() * 4); cudaMalloc(&q, g_rp.size() * 4);
    cudaMemcpy(p, g_bd.data(), g_bd.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(q, g_rp.data(), g_rp.size() * 4, cudaMemcpyHostToDevice);
    g_tab = p; g_rtab = q;
    const int MI = 19968, MO = 19968;
    std::vector<float> xs((size_t)8 * MI);
    for (float &v : xs) { const float u = (rnd() % 20001) / 10000.f - 1.f; v = u * u * u * 4.f; }
    float *x = nullptr, *y = nullptr;
    if (!ck(cudaMalloc(&x, xs.size() * 4), "malloc") || !ck(cudaMalloc(&y, (size_t)8 * MO * 4), "malloc")) return 1;
    cudaMemcpy(x, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice);
    printf("%d SMs, %zu shared bytes a block\n", g_sms, g_smem);
    const char *dir = getenv("BENCH");
    for (int t : TYPES) for (int s = 0; s < 4; s++) {
        static const int SH[4][2] = {{6656, 5003}, {19968, 2600}, {4096, 1031}, {3328, 2048}};
        Mat m = {t, SH[s][0], SH[s][1], 0, nullptr, nullptr};
        std::vector<uint8_t> f((size_t)ref_row_bytes(t, m.I) * m.O);
        random_rows(t, f.data(), f.size());
        if (mat_up(m, f.data())) bits(m, x, y);
        cudaFree(m.w); cudaFree(m.rp);
    }
    if (dir) {
        FILE *l = fopen((std::string(dir) + "/list").c_str(), "r");
        char nm[256]; Mat m = {};
        printf("microseconds a launch; S1: the GEMV, the copy with x quantized in the block, before it; S2, S4, S8: the GEMV, the copy\n");
        while (l && fscanf(l, "%255s %d %d %d", nm, &m.t, &m.I, &m.O) == 4) {
            if (m.O > MO || m.I > MI) { printf("FAIL %s: larger than this test's rows\n", nm); fails++; continue; }
            std::vector<uint8_t> f((size_t)ref_row_bytes(m.t, m.I) * m.O);
            FILE *g = fopen((std::string(dir) + "/" + nm).c_str(), "rb");
            if (!g || fread(f.data(), 1, f.size(), g) != f.size()) { printf("FAIL %s: not read\n", nm); fails++; if (g) fclose(g); continue; }
            fclose(g);
            if (mat_up(m, f.data())) { bits(m, x, y); times(m, x, y); }
            cudaFree(m.w); cudaFree(m.rp);
        }
        if (l) fclose(l); else { printf("FAIL no %s/list\n", dir); fails++; }
    }
    printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
