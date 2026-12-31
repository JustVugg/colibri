/* cuda_bdlt.cuh, a prompt's rows of a GGUF matrix on Volta through cuBLASLt. On an sm_70 device:
 *   - the f16 rows bdlt_w_k writes against the CPU's dequantized rows rounded to f16: the same halves for the types with
 *     a grid, an f16 step or two for the K-quants (their scale is rounded before the product);
 *   - y against the products of the same f16 operands summed in double, for some rows of x, whole and in panels.
 * BENCH=dir times the matrices dir/list names ("file type I O" a line) from 32 to 2048 rows.
 * Build from c/ (tests/cuda_bd_ref.c with a C compiler):
 *   nvcc -O2 -std=c++17 -arch=sm_70 tests/test_cuda_bdlt.cu tests/cuda_bd_ref.o -ldl -o tests/test_cuda_bdlt */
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
#include "../cuda_bdlt.cuh"

extern "C" {
int ref_dequant(int t, const uint8_t *row, float *out, int n);
long ref_row_bytes(int t, int n);
const char *ref_name(int t);
}
static int fails;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static bool ck(cudaError_t e, const char *w) { if (e == cudaSuccess) return true; printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); fails++; return false; }
static float held(float f) { return f != f ? f : std::min(std::max(f, -65504.f), 65504.f); }
static uint16_t f2h(float f) {   /* to nearest, ties to even */
    uint32_t u; memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x47800000u) return (uint16_t)(s | 0x7c00u);
    if (a < 0x33000000u) return (uint16_t)s;
    int e = (int)(a >> 23) - 127; uint32_t m = (a & 0x7fffffu) | 0x800000u;
    const int sh = e < -14 ? 13 + (-14 - e) : 13;
    uint32_t q = m >> sh; const uint32_t r = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
    if (r > half || (r == half && (q & 1u))) q++;
    return (uint16_t)(s | (e < -14 ? q : (((uint32_t)(e + 14) << 10) + q)));
}
static float h2f(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? ldexpf((float)(m | 1024), e - 25) : ldexpf((float)m, -24);
    return h & 0x8000 ? -v : v;
}
struct Mat { int t, I, O, rw; bd_u32 *w; };
static const bd_u32 *g_tab;
static bool mat_up(Mat &m, const uint8_t *f) {
    const long rb = ref_row_bytes(m.t, m.I);
    m.rw = (int)((rb + 3) / 4);
    std::vector<uint8_t> p((size_t)m.rw * 4 * m.O, 0);
    for (int o = 0; o < m.O; o++) memcpy(&p[(size_t)o * m.rw * 4], f + (size_t)o * rb, (size_t)rb);
    return ck(cudaMalloc(&m.w, p.size()), "malloc") && ck(cudaMemcpy(m.w, p.data(), p.size(), cudaMemcpyHostToDevice), "copy");
}
static void check(const Mat &m, const uint8_t *file, const float *x, const float *xs, float *y) {
    const long rb = ref_row_bytes(m.t, m.I);
    const int grid = m.t != 8 && m.t != 12 && m.t != 13 && m.t != 14, PN = std::min(m.O, 512), S = 130, n0 = m.O - PN;
    uint4 *wh = nullptr;
    if (!ck(cudaMalloc(&wh, (size_t)PN * m.I * 2), "malloc")) return;
    bdlt_w_launch(wh, m.w, g_tab, 100 + m.t, m.I, m.rw, n0, PN, 0);
    std::vector<uint16_t> h((size_t)PN * m.I);
    if (!ck(cudaDeviceSynchronize(), "bdlt_w_k") || !ck(cudaMemcpy(h.data(), wh, h.size() * 2, cudaMemcpyDeviceToHost), "copy")) return;
    cudaFree(wh);
    std::vector<float> f((size_t)m.O * m.I);
    #pragma omp parallel for
    for (int o = 0; o < m.O; o++) ref_dequant(m.t, file + (size_t)o * rb, &f[(size_t)o * m.I], m.I);
    long diff = 0; double worst = 0, big = 0;
    for (size_t i = 0; i < h.size(); i++) {
        const float r = f[(size_t)n0 * m.I + i]; const uint16_t q = f2h(held(r));
        big = std::max(big, (double)fabsf(r));
        if (q != h[i] && !(h2f(q) == 0.f && h2f(h[i]) == 0.f)) { diff++; worst = std::max(worst, (double)fabsf(h2f(q) - h2f(h[i]))); }
    }
    if (grid ? diff != 0 : worst > big * 4e-3) { printf("FAIL %s: %ld of %zu halves differ, by %g at most (the largest weight %g)\n", ref_name(m.t), diff, h.size(), worst, big); fails++; }
    cudaMemset(y, 0xff, (size_t)S * m.O * 4);
    const int took = bdlt_launch(y, x, m.w, g_tab, 100 + m.t, m.I, m.O, m.rw, S, 0);
    std::vector<float> g((size_t)S * m.O);
    if (!ck(cudaDeviceSynchronize(), "bdlt_launch") || !ck(cudaMemcpy(g.data(), y, g.size() * 4, cudaMemcpyDeviceToHost), "copy")) return;
    if (!took) { printf("FAIL %s [%d x %d]: not taken\n", ref_name(m.t), m.O, m.I); fails++; return; }
    double e2 = 0, r2 = 0, mx = 0;
    static const int R[4] = {0, 63, 64, 129};
    for (int k = 0; k < 4; k++) {
        std::vector<float> xr((size_t)m.I);
        for (int i = 0; i < m.I; i++) xr[i] = h2f(f2h(held(xs[(size_t)R[k] * m.I + i])));
        #pragma omp parallel for reduction(+ : e2, r2) reduction(max : mx)
        for (int o = 0; o < m.O; o++) {
            double s = 0;
            if (grid) for (int i = 0; i < m.I; i++) s += (double)xr[i] * h2f(f2h(held(f[(size_t)o * m.I + i])));
            else for (int i = 0; i < m.I; i++) s += (double)xr[i] * f[(size_t)o * m.I + i];
            const double d = g[(size_t)R[k] * m.O + o] - s;
            e2 += d * d; r2 += s * s; mx = std::max(mx, fabs(d));
        }
    }
    const double rel = sqrt(e2 / r2);
    long nan = 0; for (float v : g) nan += !std::isfinite(v);
    printf("%s %-8s [%5d x %-5d] halves off %ld, y against double: rms %.2e of y's, max %.2e\n", rel < (grid ? 1e-4 : 3e-3) && !nan ? "ok  " : "FAIL", ref_name(m.t), m.O, m.I, diff, rel, mx);
    if (!(rel < (grid ? 1e-4 : 3e-3)) || nan) fails++;
}
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static void times(const Mat &m, const float *x, float *y) {
    uint4 *wh = nullptr;
    if (!ck(cudaMalloc(&wh, (size_t)m.O * m.I * 2), "malloc")) return;
    std::vector<double> d;
    for (int r = 0; r < 6; r++) {
        cudaDeviceSynchronize(); const double t0 = now();
        bdlt_w_launch(wh, m.w, g_tab, 100 + m.t, m.I, m.rw, 0, m.O, 0); cudaDeviceSynchronize();
        if (r) d.push_back((now() - t0) * 1e3);
    }
    cudaFree(wh);
    printf("%-8s %6d x %-5d decode %.2f ms", ref_name(m.t), m.O, m.I, med(d));
    for (int S : {32, 64, 128, 256, 512, 1024, 2048}) {
        std::vector<double> u;
        for (int r = 0; r < 6; r++) {
            cudaDeviceSynchronize(); const double t0 = now();
            const int took = bdlt_launch(y, x, m.w, g_tab, 100 + m.t, m.I, m.O, m.rw, S, 0);
            if (!ck(cudaDeviceSynchronize(), "timing") || !took) { printf(" not taken\n"); fails++; return; }
            if (r) u.push_back((now() - t0) * 1e3);
        }
        const double t = med(u);
        printf(" | S%d %.2f ms %.0f T", S, t, 2.0 * S * m.I * m.O / t / 1e9);
    }
    printf("\n"); fflush(stdout);
}
int main(void) {
    if (f2h(1.f) != 0x3c00 || f2h(65504.f) != 0x7bff || f2h(6e-8f) != 1 || f2h(-0.1f) != 0xae66 || h2f(0x3555) != 0.33325195f) { printf("FAIL: the test's own rounding\n"); return 1; }
    int n = 0, major = 0, minor = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1 || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess || major != 7 || minor != 0) { printf("no sm_70 device: nothing run\n"); return 0; }
    std::vector<uint32_t> bd(BDT_CU_WORDS); bd_cu_tab_fill(bd.data());
    bd_u32 *p = nullptr; cudaMalloc(&p, bd.size() * 4); cudaMemcpy(p, bd.data(), bd.size() * 4, cudaMemcpyHostToDevice); g_tab = p;
    bdlt_open(); if (!bdlt_ready()) { printf("FAIL: no cuBLASLt handle\n"); return 1; }
    const char *dir = getenv("BENCH"); if (!dir) { printf("BENCH=dir with a list of matrices is needed\n"); return 1; }
    const int SM = 2048, MI = 19968, MO = 19968;
    std::vector<float> xs((size_t)SM * MI); unsigned long long s = 0x9e3779b97f4a7c15ull;
    for (float &v : xs) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; const float u = (float)((s >> 11) % 20001) / 10000.f - 1.f; v = u * u * u * 4.f; }
    float *x = nullptr, *y = nullptr;
    if (!ck(cudaMalloc(&x, xs.size() * 4), "malloc") || !ck(cudaMalloc(&y, (size_t)SM * MO * 4), "malloc")) return 1;
    cudaMemcpy(x, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice);
    FILE *l = fopen((std::string(dir) + "/list").c_str(), "r");
    char nm[256]; Mat m = {};
    while (l && fscanf(l, "%255s %d %d %d", nm, &m.t, &m.I, &m.O) == 4) {
        if (m.O > MO || m.I > MI) { printf("FAIL %s: larger than this test's rows\n", nm); fails++; continue; }
        std::vector<uint8_t> f((size_t)ref_row_bytes(m.t, m.I) * m.O);
        FILE *g = fopen((std::string(dir) + "/" + nm).c_str(), "rb");
        if (!g || fread(f.data(), 1, f.size(), g) != f.size()) { printf("FAIL %s: not read\n", nm); fails++; if (g) fclose(g); continue; }
        fclose(g);
        if (mat_up(m, f.data())) { check(m, f.data(), x, xs.data(), y); if (!getenv("COLI_CUDA_BD_LT_MB")) times(m, x, y); }
        cudaFree(m.w); m.w = nullptr;
    }
    if (l) fclose(l); else { printf("FAIL no %s/list\n", dir); fails++; }
    printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
