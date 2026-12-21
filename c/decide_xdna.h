/* decide_xdna.h: a decision engine's encoder matrices on an AMD XDNA2 NPU (Windows), opt-in with COLI_XDNA=1 (coli --xdna).
 *
 * The products Y = X W^T + bias of an encoder whose inputs are 1024 wide (GLiNER2.5-Decide's DeBERTa-v3-large: qkv
 * 1024 -> 3072, out 1024 -> 1024, FFN up 1024 -> 4096; FFN down 4096 -> 1024 as four products of 1024 inputs summed on
 * the host) run on the NPU through the optional helper beside the executable (coli_xdna.dll, its m_ exports) and one
 * artifact in xdna\ beside it: decide_256x1024x1024.xclbin, mlir-aie's whole_array bf16 -> f32 (tiles 64x64x32, 8
 * columns), with an instruction stream per output width (decide_256x1024x{3072,1024,4096}.bin). One hardware context
 * for every product: the cores' program depends on the inputs' width and the tile alone, and switching contexts costs
 * ~3 ms a product. Rows go 256 at a time, the last block padded with zeros; each weight is turned into bf16 [k][n] and
 * copied to the device once, at its first product.
 *
 * Inputs and weights are rounded to bf16 and the sums kept in f32: not the CPU's arithmetic, so a decision's
 * probabilities move a little. Anything this does not take (another width, another format, no helper, no artifact, a
 * failed product) returns 0 and the caller runs its own product; a failure turns the NPU off for the process.
 * Radeon 8060S host (Ryzen AI Max+ 395), the products of a 256-token pass: 150 ms with one context, 339 with four. */
#ifndef DECIDE_XDNA_H
#define DECIDE_XDNA_H
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int  (*dxn_open_fn)(const char *xclbin);
typedef int  (*dxn_stream_fn)(const char *insts, uint32_t m, uint32_t k, uint32_t n);
typedef int  (*dxn_weight_fn)(const void *bf16, uint64_t bytes);
typedef int  (*dxn_run_fn)(int s, int w, const void *a, uint64_t a_bytes, void *c, uint64_t c_bytes);
typedef const char *(*dxn_err_fn)(void);

enum { DXN_M = 256, DXN_K = 1024, DXN_MAXW = 256 };
static struct {
    int on;                       /* 1 ready, 0 not asked or not able, -1 turned off by a failure */
    dxn_stream_fn stream; dxn_weight_fn weight; dxn_run_fn run; dxn_err_fn err;
    int s3072, s1024, s4096;      /* instruction streams by output width */
    struct { const void *w; int parts, s, id[4]; } tab[DXN_MAXW];
    int ntab;
    uint16_t *a; float *c;        /* [256][1024] bf16 in, [256][4096] f32 out */
    long long products; double ms;
} g_dxn;

static uint16_t dxn_bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }

static void dxn_report(void) {
    if (g_dxn.products)
        fprintf(stderr, "[xdna] decide: %lld products on the NPU, %.1f ms\n", g_dxn.products, g_dxn.ms);
}

/* COLI_XDNA=1: the helper and the artifact beside the executable, or a line saying what is missing */
static void dxn_init(const char *engine) {
    const char *e = getenv("COLI_XDNA");
    if (!(e && *e == '1')) return;
    char dir[MAX_PATH], p[MAX_PATH + 64];
    DWORD n = GetModuleFileNameA(NULL, dir, MAX_PATH);
    if (!n || n >= MAX_PATH) return;
    char *sl = strrchr(dir, '\\');
    if (sl) *sl = 0;
    snprintf(p, sizeof p, "%s\\coli_xdna.dll", dir);
    HMODULE h = LoadLibraryExA(p, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!h) { fprintf(stderr, "[xdna] %s: no helper at %s: the CPU\n", engine, p); return; }
    dxn_open_fn op = (dxn_open_fn)(void (*)(void))GetProcAddress(h, "coli_xdna_helper_m_open");
    g_dxn.stream = (dxn_stream_fn)(void (*)(void))GetProcAddress(h, "coli_xdna_helper_m_stream");
    g_dxn.weight = (dxn_weight_fn)(void (*)(void))GetProcAddress(h, "coli_xdna_helper_m_weight");
    g_dxn.run = (dxn_run_fn)(void (*)(void))GetProcAddress(h, "coli_xdna_helper_m_run");
    g_dxn.err = (dxn_err_fn)(void (*)(void))GetProcAddress(h, "coli_xdna_helper_last_error");
    if (!op || !g_dxn.stream || !g_dxn.weight || !g_dxn.run || !g_dxn.err) {
        fprintf(stderr, "[xdna] %s: the helper has no multi-operation exports (an older coli_xdna.dll): the CPU\n", engine);
        return;
    }
    snprintf(p, sizeof p, "%s\\xdna\\decide_256x1024x1024.xclbin", dir);
    if (op(p) != 0) { fprintf(stderr, "[xdna] %s: %s did not open (%s): the CPU\n", engine, p, g_dxn.err()); return; }
    int *sid[3] = {&g_dxn.s3072, &g_dxn.s1024, &g_dxn.s4096};
    const int ns[3] = {3072, 1024, 4096};
    for (int i = 0; i < 3; i++) {
        snprintf(p, sizeof p, "%s\\xdna\\decide_256x1024x%d.bin", dir, ns[i]);
        *sid[i] = g_dxn.stream(p, DXN_M, DXN_K, (uint32_t)ns[i]);
        if (*sid[i] < 0) { fprintf(stderr, "[xdna] %s: %s refused (%s): the CPU\n", engine, p, g_dxn.err()); return; }
    }
    g_dxn.a = (uint16_t *)malloc((size_t)DXN_M * DXN_K * 2);
    g_dxn.c = (float *)malloc((size_t)DXN_M * 4096 * 4);
    if (!g_dxn.a || !g_dxn.c) return;
    g_dxn.on = 1;
    atexit(dxn_report);
    fprintf(stderr, "[xdna] %s: the encoder's matrices of 1024 inputs on the NPU (bf16 in, f32 sums)\n", engine);
}

static void dxn_off(const char *what) {
    fprintf(stderr, "[xdna] decide: %s failed (%s): the CPU from here on\n", what, g_dxn.err ? g_dxn.err() : "");
    g_dxn.on = -1;
}

/* W [n][k] f32 as bf16 [1024][n] parts on the device, once: the entry's index, or -1 */
static int dxn_prepare(const float *W, int n, int k) {
    for (int i = 0; i < g_dxn.ntab; i++) if (g_dxn.tab[i].w == W) return i;
    if (g_dxn.ntab >= DXN_MAXW) return -1;
    const int parts = k / DXN_K, s = n == 3072 ? g_dxn.s3072 : n == 4096 ? g_dxn.s4096 : g_dxn.s1024;
    uint16_t *t = (uint16_t *)malloc((size_t)DXN_K * n * 2);
    if (!t) return -1;
    const int e = g_dxn.ntab;
    g_dxn.tab[e].w = W; g_dxn.tab[e].parts = parts; g_dxn.tab[e].s = s;
    for (int p = 0; p < parts; p++) {
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < DXN_K; j++)
            for (int o = 0; o < n; o++) t[(size_t)j * n + o] = dxn_bf(W[(size_t)o * k + (size_t)p * DXN_K + j]);
        g_dxn.tab[e].id[p] = g_dxn.weight(t, (uint64_t)DXN_K * n * 2);
        if (g_dxn.tab[e].id[p] < 0) { free(t); dxn_off("a weight's copy"); return -1; }
    }
    free(t);
    g_dxn.ntab++;
    return e;
}

/* Y [M][n] = X [M][k] W^T + bias on the NPU: 1 done, 0 the caller's product */
static int dxn_gemm(float *Y, const float *X, int M, const QiMat *W, const float *bias) {
    if (g_dxn.on != 1 || M < 1 || W->fmt != QI_F32 || (W->ld && W->ld != W->K)) return 0;
    const int n = W->N, k = W->K;
    if (!((k == DXN_K && (n == 3072 || n == 1024 || n == 4096)) || (k == 4 * DXN_K && n == 1024))) return 0;
    LARGE_INTEGER f0, t0, t1;
    QueryPerformanceFrequency(&f0); QueryPerformanceCounter(&t0);
    const int e = dxn_prepare((const float *)W->w, n, k);
    if (e < 0) return 0;
    for (int r0 = 0; r0 < M; r0 += DXN_M) {
        const int m = M - r0 < DXN_M ? M - r0 : DXN_M;
        for (int p = 0; p < g_dxn.tab[e].parts; p++) {
            uint16_t *a = g_dxn.a;
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < DXN_M; i++) {
                if (i < m) {
                    const float *x = X + (size_t)(r0 + i) * k + (size_t)p * DXN_K;
                    for (int j = 0; j < DXN_K; j++) a[(size_t)i * DXN_K + j] = dxn_bf(x[j]);
                } else memset(a + (size_t)i * DXN_K, 0, DXN_K * 2);
            }
            if (g_dxn.run(g_dxn.tab[e].s, g_dxn.tab[e].id[p], a, (uint64_t)DXN_M * DXN_K * 2, g_dxn.c, (uint64_t)DXN_M * n * 4) != 0) {
                dxn_off("a product");
                return 0;
            }
            const float *c = g_dxn.c;
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < m; i++) {
                float *y = Y + (size_t)(r0 + i) * n;
                const float *ci = c + (size_t)i * n;
                if (p == 0) for (int o = 0; o < n; o++) y[o] = ci[o] + (bias ? bias[o] : 0.f);
                else for (int o = 0; o < n; o++) y[o] += ci[o];
            }
            g_dxn.products++;
        }
    }
    QueryPerformanceCounter(&t1);
    g_dxn.ms += (double)(t1.QuadPart - t0.QuadPart) * 1e3 / (double)f0.QuadPart;
    return 1;
}
#else
static void dxn_init(const char *engine) { (void)engine; }
static int dxn_gemm(float *Y, const float *X, int M, const QiMat *W, const float *bias) { (void)Y; (void)X; (void)M; (void)W; (void)bias; return 0; }
#endif
#endif
