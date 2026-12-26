/* A GGUF's block formats on the CUDA device (cuda_bd.cuh): every ggml block type the
 * backend takes, random blocks with sane scale fields, against the CPU's decoders
 * (ggml_quants.h through tests/cuda_bd_ref.c):
 *   - the integer form's types against the CPU's integer form (the same codes, scales and
 *     integer sums, in double), the float form's against the CPU's dequantized rows;
 *   - a verify's 2, 3 and 4 rows, sharing every weight load, each with the bits of the
 *     same row alone (a decode step's);
 *   - the routed experts of the dense chain (coli_cuda_moe_async, CcMoe.fmt >= 100) against
 *     the CPU's integer form, a row and a verify's; Inkling-2's (SiTU-GLU, NVFP4's integer step,
 *     each expert's scales outside its blocks) too; with some of them in page-locked host
 *     memory (a host pool), read over the bus or staged, the same bits;
 *   - the backend's path: coli_cuda_tensor_upload of the file's rows (padded to words on the
 *     device where a row is not), the dense chain's matmul, the same bits as the kernel's;
 *   - a SwiGLU's gate and up of a decode step's rows in one pass (bd_glu_launch), the bits of the
 *     two GEMVs and the elementwise product;
 *   - the tensor cores' integer steps (bd_mmg_launch, sm_80 on) of 1 to 8 rows, each row the bits
 *     of the GEMV's same row alone; again with x's quantization kept (g_bd_x_same), and after
 *     another x at the same address without it.
 * BENCH=1 also times the GEMV at a few shapes, 1 to 4 rows. Build from c/:
 *   gcc -O2 -c tests/cuda_bd_ref.c -o tests/cuda_bd_ref.o
 *   nvcc -O2 -std=c++17 -arch=native tests/test_cuda_bd.cu tests/cuda_bd_ref.o -o tests/test_cuda_bd */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include "../backend_cuda.cu"

extern "C" {
int ref_unpack(int t, const uint8_t *row, int n, int8_t *w8, float *sw, float *mw);
void ref_quant(const float *x, int n, int8_t *xq, float *dx, int32_t *xs);
int ref_dequant(int t, const uint8_t *row, float *out, int n);
long ref_row_bytes(int t, int n);
int ref_block_bytes(int t);
int ref_block_elems(int t);
const char *ref_name(int t);
}

static int fails;
static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (unsigned)(g_rng >> 11); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* sane scale fields in a random block (test_vk_chain.c's bd_fix, with the float-form types) */
static void bd_fix(int t, uint8_t *b) {
#define F16AT(o) do { b[o] = 0x00; b[(o) + 1] = (uint8_t)(0x24 + rnd() % 3); } while (0)
    switch (t) {
    case 12: case 13: F16AT(0); F16AT(2); break;   /* Q4_K, Q5_K */
    case 3: F16AT(0); F16AT(2); break;             /* Q4_1 */
    /* Q5_1: its min -16 d, as a quantizer sets it for a block about zero (its least weight). A random
     * positive one made every weight of a block positive, and 40 rows of {Q5_1, Q5_1} through the f16
     * tiles came 0.0195 off (0.0121 with the min's sign alone), through hcg's tiles and hcm's alike */
    case 7: F16AT(0); b[2] = 0x00; b[3] = (uint8_t)(0x80 | (b[1] + 0x10)); break;
    case 10: F16AT(80); F16AT(82); break;          /* Q2_K */
    case 11: F16AT(108); break;                    /* Q3_K */
    case 14: F16AT(208); break;                    /* Q6_K */
    /* F16, BF16: b is one value here, of either sign, magnitudes 2^-9 .. 2^-1 */
    case 1: b[1] = (uint8_t)((rnd() & 0x80) | (0x18 + rnd() % 20)); break;
    case 30: { int e = 118 + (int)(rnd() % 8); b[1] = (uint8_t)((rnd() & 0x80) | (e >> 1)); b[0] = (uint8_t)(((e & 1) << 7) | (b[0] & 0x7f)); break; }
    case 34: F16AT(52); break;                     /* TQ1_0 */
    case 35: F16AT(64); break;                     /* TQ2_0 */
    case 39: b[0] = (uint8_t)(122 + rnd() % 4); break;   /* MXFP4: e8m0 */
    case 40: break;                                /* NVFP4: ue4m3 scales, any byte finite */
    case 29: {   /* IQ1_M: d is the scales' four top nibbles: 0x24n0, n of 0..2 */
        int n1 = (int)(rnd() % 3);
        b[49] = (uint8_t)(b[49] & 0x0F); b[51] = (uint8_t)((b[51] & 0x0F) | (n1 << 4));
        b[53] = (uint8_t)((b[53] & 0x0F) | (4 << 4)); b[55] = (uint8_t)((b[55] & 0x0F) | (2 << 4));
        break; }
    default: F16AT(0); break;
    }
#undef F16AT
}

static bd_u32 *g_tab;
static int g_batch_ok;   /* shapes whose batched launch was checked bit for bit */
static size_t g_smem;
static int g_glu;   /* types and shapes whose gate and up went through bd_glu_launch */
/* silu(g) * u as CC_EW_SWIGLU (cuda_chain.cu's cc_ew_k) has it */
__global__ static void swiglu_ref_k(float *y, const float *g, const float *u, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) { float a = g[i]; y[i] = (a / (1.f + expf(-a))) * u[i]; }
}

/* type t at I inputs, O rows: the rows against the CPU, a verify's rows against the rows alone */
static void check(int t, int I, int O, int bench) {
    long rb = ref_row_bytes(t, I);
    int bb = ref_block_bytes(t), be = ref_block_elems(t);
    if (rb <= 0 || I % be) return;
    int rw = (int)((rb + 3) / 4), fmt = 100 + t;
    uint8_t *w = (uint8_t *)calloc((size_t)O, (size_t)rw * 4);
    for (int o = 0; o < O; o++) {
        uint8_t *r = w + (size_t)o * rw * 4;
        for (long i = 0; i < rb; i++) r[i] = (uint8_t)rnd();
        for (long k = 0; k + bb <= rb; k += bb) bd_fix(t, r + k);
    }
    const int SM = 4;
    float *x = (float *)malloc((size_t)SM * I * 4);
    for (int i = 0; i < SM * I; i++) x[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f;
    bd_u32 *wd; float *xd, *yd;
    cudaMalloc(&wd, (size_t)O * rw * 4); cudaMalloc(&xd, (size_t)SM * I * 4); cudaMalloc(&yd, (size_t)SM * O * 4);
    cudaMemcpy(wd, w, (size_t)O * rw * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(xd, x, (size_t)SM * I * 4, cudaMemcpyHostToDevice);
    float *one = (float *)malloc((size_t)SM * O * 4), *got = (float *)malloc((size_t)SM * O * 4);
    int ok = 1;
    for (int s = 0; s < SM; s++) ok &= bd_gemv_launch(yd + (size_t)s * O, xd + (size_t)s * I, wd, g_tab, fmt, I, O, rw, 1, g_smem, 0, 0);
    ok &= cudaDeviceSynchronize() == cudaSuccess;
    cudaMemcpy(one, yd, (size_t)SM * O * 4, cudaMemcpyDeviceToHost);
    if (!ok) { printf("FAIL %s [%d x %d]: the launch failed (%s)\n", ref_name(t), O, I, cudaGetErrorString(cudaGetLastError())); fails++; goto out; }
    if (!bench) {   /* the batched launch (a decode step's experts, x quantized once): each row the bits of its own launch */
        BdBatch P = {};
        float *yb = NULL;
        cudaMalloc(&yb, (size_t)SM * O * 4);
        cudaMemset(yb, 0, (size_t)SM * O * 4);
        for (int s = 0; s < SM; s++) { P.W[s] = wd; P.y[s] = yb + (size_t)s * O; P.r[s] = s; }
        const uint4 *gq = bd_xq_quant_rows(xd, SM, I, 0);
        if (gq && bd_gemv_batch_launch(P, SM, fmt, g_tab, I, O, rw, gq, SM, g_smem, 0)) {
            float *b = (float *)malloc((size_t)SM * O * 4);
            const int okb = cudaDeviceSynchronize() == cudaSuccess;
            cudaMemcpy(b, yb, (size_t)SM * O * 4, cudaMemcpyDeviceToHost);
            if (!okb || memcmp(b, one, (size_t)SM * O * 4)) { printf("FAIL %s [%d x %d]: the batched launch's rows differ from their own launches\n", ref_name(t), O, I); fails++; }
            else g_batch_ok++;
            free(b);
        }
        cudaFree(yb);
    }
    {
        /* against the CPU: the integer form's sums from its own codes, or the dequantized row */
        int idot = bdi_has(t);
        int8_t *w8 = (int8_t *)malloc(I), *xq = (int8_t *)malloc(I);
        float *sw = (float *)malloc((size_t)I / 16 * 4), *mw = (float *)malloc((size_t)I / 16 * 4), *dx = (float *)malloc((size_t)I / 32 * 4);
        float *deq = (float *)malloc((size_t)I * 4);
        int32_t *xs = (int32_t *)malloc((size_t)I / 16 * 4);
        double worst = 0;
        for (int s = 0; s < SM && ok; s++) {
            ref_quant(x + (size_t)s * I, I, xq, dx, xs);
            for (int o = 0; o < O; o++) {
                const uint8_t *r = w + (size_t)o * rw * 4;
                double ref = 0, mag = 0;
                if (idot) {
                    if (ref_unpack(t, r, I, w8, sw, mw)) { ok = 0; break; }
                    for (int b = 0; b < I / 32; b++) {
                        double s0 = 0, s1 = 0, a0 = 0, a1 = 0;
                        for (int i = 0; i < 16; i++) { s0 += w8[32 * b + i] * xq[32 * b + i]; a0 += fabs((double)w8[32 * b + i] * xq[32 * b + i]); }
                        for (int i = 16; i < 32; i++) { s1 += w8[32 * b + i] * xq[32 * b + i]; a1 += fabs((double)w8[32 * b + i] * xq[32 * b + i]); }
                        ref += (double)dx[b] * ((double)sw[2 * b] * s0 + (double)sw[2 * b + 1] * s1 - (double)mw[2 * b] * xs[2 * b] - (double)mw[2 * b + 1] * xs[2 * b + 1]);
                        mag += fabs((double)dx[b]) * (fabs((double)sw[2 * b]) * a0 + fabs((double)sw[2 * b + 1]) * a1 +
                                                      fabs((double)mw[2 * b] * xs[2 * b]) + fabs((double)mw[2 * b + 1] * xs[2 * b + 1]));
                    }
                } else {
                    if (ref_dequant(t, r, deq, I)) { ok = 0; break; }
                    for (int i = 0; i < I; i++) { ref += (double)deq[i] * x[(size_t)s * I + i]; mag += fabs((double)deq[i] * x[(size_t)s * I + i]); }
                }
                double e = fabs(one[(size_t)s * O + o] - ref) / (mag + 1e-6);
                if (!(e <= worst)) worst = e;   /* NaN too */
            }
        }
        if (!ok) { printf("FAIL %s: the CPU's decoder refused the row\n", ref_name(t)); fails++; }
        else if (!(worst <= 2e-5)) { printf("FAIL %s [%d x %d]: %s off by %.3g of the terms' magnitude\n", ref_name(t), O, I, idot ? "integer form" : "float form", worst); fails++; }
        else printf("%-8s [%6d x %5d] %s: within %.2g of the CPU's\n", ref_name(t), O, I, idot ? "integer form" : "float form  ", worst);
        free(w8); free(xq); free(sw); free(mw); free(dx); free(deq); free(xs);
    }
    /* the backend's upload (the file's rows, unpadded) and the chain's matmul: the kernel's bits */
    if (ok) {
        uint8_t *packed = (uint8_t *)malloc((size_t)O * rb);
        for (int o = 0; o < O; o++) memcpy(packed + (size_t)o * rb, w + (size_t)o * rw * 4, (size_t)rb);
        ColiCudaTensor *ct = NULL;
        /* the backend's block: ggml's, or 32 values for F16 and BF16 (blockdec_host.h) */
        int okb = coli_cuda_tensor_upload(&ct, packed, NULL, fmt, I, O, 0) && coli_cuda_block_elems(fmt) == (t == 1 || t == 30 ? 32 : be);
        cudaMemset(yd, 0, (size_t)SM * O * 4);
        for (int s = 0; s < SM && okb; s++) okb = coli_cuda_tensor_gemm_async(ct, yd + (size_t)s * O, xd + (size_t)s * I, 1, NULL);
        okb = okb && cudaDeviceSynchronize() == cudaSuccess;
        cudaMemcpy(got, yd, (size_t)SM * O * 4, cudaMemcpyDeviceToHost);
        if (!okb || memcmp(got, one, (size_t)SM * O * 4)) { printf("FAIL %s [%d x %d]: the backend's upload and matmul differ from the kernel's\n", ref_name(t), O, I); fails++; }
        /* a prompt chunk's rows (40: past the GEMV's 8) through the f16 tiles where the device has
         * them, against the dequantized rows in double: f16 operands, to 1e-2 of the terms' magnitude */
        if (okb && I % 64 == 0) {
            const int SG = 40;
            float *xg = (float *)malloc((size_t)SG * I * 4), *yg = (float *)malloc((size_t)SG * O * 4), *deq = (float *)malloc((size_t)I * 4);
            float *dxg, *dyg;
            for (int i = 0; i < SG * I; i++) xg[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f;
            cudaMalloc(&dxg, (size_t)SG * I * 4); cudaMalloc(&dyg, (size_t)SG * O * 4);
            cudaMemcpy(dxg, xg, (size_t)SG * I * 4, cudaMemcpyHostToDevice);
            int okg = coli_cuda_tensor_gemm_async(ct, dyg, dxg, SG, NULL) && cudaDeviceSynchronize() == cudaSuccess;
            cudaMemcpy(yg, dyg, (size_t)SG * O * 4, cudaMemcpyDeviceToHost);
            double worst = 0;
            for (int o = 0; o < O && okg; o++) {
                if (ref_dequant(t, w + (size_t)o * rw * 4, deq, I)) { okg = 0; break; }
                for (int r = 0; r < SG; r += 13) {
                    double ref = 0, mag = 0;
                    for (int i = 0; i < I; i++) { ref += (double)deq[i] * xg[(size_t)r * I + i]; mag += fabs((double)deq[i] * xg[(size_t)r * I + i]); }
                    double e = fabs(yg[(size_t)r * O + o] - ref) / (mag + 1e-6);
                    if (!(e <= worst)) worst = e;
                }
            }
            if (!okg || !(worst <= 1e-2)) { printf("FAIL %s [%d x %d]: %d rows off by %.3g\n", ref_name(t), O, I, SG, worst); fails++; }
            else if (I == 2048 && O == 300) printf("%-8s [%6d x %5d] %d rows (tiles): within %.2g of the dequantized rows\n", ref_name(t), O, I, SG, worst);
            cudaFree(dxg); cudaFree(dyg); free(xg); free(yg); free(deq);
        }
        if (ct) coli_cuda_tensor_free(ct);
        free(packed);
    }
    /* a verify's rows together: the rows alone's bits; x quantized by each block, once for all of
     * them (bdx_quant_k) and read from global memory, and once and copied into each block's shared
     * memory (bd_gemv_xs: three rows or more, where x fits) alike */
    static const char *const how[3] = {"by each block", "once", "once, in shared memory"};
    for (int pq = 0; pq < 3 && ok && bdi_has(t); pq++) {
        g_bd_preq_force = pq > 0; g_bd_xs_force = pq == 2;
        for (int S = 1; S <= SM && ok; S++) {
            cudaMemset(yd, 0, (size_t)SM * O * 4);
            int okl = bd_gemv_launch(yd, xd, wd, g_tab, fmt, I, O, rw, S, g_smem, 0, 0) && cudaDeviceSynchronize() == cudaSuccess;
            cudaMemcpy(got, yd, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
            if (!okl || memcmp(got, one, (size_t)S * O * 4)) {
                printf("FAIL %s [%d x %d]: %d rows (x quantized %s) differ from the rows alone\n", ref_name(t), O, I, S, how[pq]);
                fails++;
            }
        }
        g_bd_preq_force = -1; g_bd_xs_force = -1;
    }
    for (int S = 2; S <= SM && ok && !bdi_has(t); S++) {
        cudaMemset(yd, 0, (size_t)SM * O * 4);
        int okl = bd_gemv_launch(yd, xd, wd, g_tab, fmt, I, O, rw, S, g_smem, 0, 0) && cudaDeviceSynchronize() == cudaSuccess;
        cudaMemcpy(got, yd, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
        if (!okl || memcmp(got, one, (size_t)S * O * 4)) { printf("FAIL %s [%d x %d]: %d rows differ from the rows alone\n", ref_name(t), O, I, S); fails++; }
    }
    /* a SwiGLU's gate and up in one pass (bd_glu_launch: a decode step's shared expert), 1 to 4
     * rows: the bits of the two GEMVs and CC_EW_SWIGLU's product */
    if (ok && bdi_has(t)) {
        /* Q1_0 took the float form before the checks after it were written: its up rows' draws put back, so those
         * checks keep the draws they had */
        const auto rng0 = g_rng;
        uint8_t *wu = (uint8_t *)calloc((size_t)O, (size_t)rw * 4);
        for (int o = 0; o < O; o++) {
            uint8_t *r = wu + (size_t)o * rw * 4;
            for (long i = 0; i < rb; i++) r[i] = (uint8_t)rnd();
            for (long k = 0; k + bb <= rb; k += bb) bd_fix(t, r + k);
        }
        if (t == 41) g_rng = rng0;
        bd_u32 *ud; float *gd, *vd;
        cudaMalloc(&ud, (size_t)O * rw * 4); cudaMalloc(&gd, (size_t)SM * O * 4); cudaMalloc(&vd, (size_t)SM * O * 4);
        cudaMemcpy(ud, wu, (size_t)O * rw * 4, cudaMemcpyHostToDevice);
        float *want = (float *)malloc((size_t)SM * O * 4);
        /* x in each of its forms, as the verify's rows above: the one pass's bits in all of them */
        for (int pq = 0; pq < 3; pq++) {
            g_bd_preq_force = pq > 0; g_bd_xs_force = pq == 2;
            for (int S = 1; S <= SM; S++) {
                cudaMemset(yd, 0, (size_t)SM * O * 4);
                int okg = bd_gemv_launch(gd, xd, wd, g_tab, fmt, I, O, rw, S, g_smem, 0, 0) && bd_gemv_launch(vd, xd, ud, g_tab, fmt, I, O, rw, S, g_smem, 0, 0);
                if (okg) swiglu_ref_k<<<(S * O + 255) / 256, 256>>>(gd, gd, vd, S * O);
                okg = okg && bd_glu_launch(yd, xd, wd, ud, g_tab, fmt, I, O, rw, S, g_smem, 0) && cudaDeviceSynchronize() == cudaSuccess;
                cudaMemcpy(want, gd, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(got, yd, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
                if (!okg || memcmp(got, want, (size_t)S * O * 4)) {
                    printf("FAIL %s [%d x %d]: the gate and up of %d rows in one pass (x quantized %s) differ\n", ref_name(t), O, I, S, how[pq]);
                    fails++;
                }
            }
        }
        g_bd_preq_force = -1; g_bd_xs_force = -1;
        g_glu++;
        free(want); free(wu); cudaFree(ud); cudaFree(gd); cudaFree(vd);
    }
    if (bench) {
        /* copies of the matrix past the card's L2 (BENCH_MB, default 256), read in turn: a
         * decode step reads every matrix once, nothing of it is in L2 the next time */
        size_t mb = (size_t)O * rw * 4, want = (size_t)(getenv("BENCH_MB") ? atoi(getenv("BENCH_MB")) : 256) << 20;
        int ncopy = mb >= want ? 1 : (int)(want / mb);
        bd_u32 *wb = NULL;
        if (cudaMalloc(&wb, mb * ncopy) != cudaSuccess) { ncopy = 1; wb = wd; }
        else for (int c = 0; c < ncopy; c++) cudaMemcpy((uint8_t *)wb + mb * c, wd, mb, cudaMemcpyDeviceToDevice);
        int smax = getenv("BENCH_ROWS") ? atoi(getenv("BENCH_ROWS")) : 4;
        printf("  %-8s [%6d x %5d] %6.1f MB:", ref_name(t), O, I, (double)mb / 1e6);
        for (int S = 1; S <= smax; S++) {
            double best = 1e9;
            for (int k = 0; k < 5; k++) {
                cudaDeviceSynchronize(); double t0 = now();
                for (int j = 0; j < 40; j++)
                    bd_gemv_launch(yd, xd, (const bd_u32 *)((uint8_t *)wb + mb * (j % ncopy)), g_tab, fmt, I, O, rw, S, g_smem, 0, 0);
                cudaDeviceSynchronize(); double dt = (now() - t0) / 40;
                if (dt < best) best = dt;
            }
            printf(" %d: %.1f us (%.0f GB/s)", S, best * 1e6, (double)mb / best / 1e9);
        }
        printf("\n");
        /* BENCH_BATCH=n: a decode step's n routed experts of this type and shape in one batched launch
         * (bd_gemv_i8_bk), each its own copy of the matrix, one row of x */
        const int nb = getenv("BENCH_BATCH") ? atoi(getenv("BENCH_BATCH")) : 0;
        if (nb > 0 && nb <= BD_BATCH_MAX) {
            const uint4 *gq = bd_xq_quant_rows(xd, 1, I, 0);
            float *yb = NULL;
            cudaMalloc(&yb, (size_t)nb * O * 4);
            double best = 1e9;
            int okb = gq != NULL;
            for (int k = 0; k < 5 && okb; k++) {
                cudaDeviceSynchronize(); double t0 = now();
                for (int j = 0; j < 40 && okb; j++) {
                    BdBatch P = {};
                    for (int z = 0; z < nb; z++) {
                        P.W[z] = (const bd_u32 *)((uint8_t *)wb + mb * ((j * nb + z) % ncopy)); P.y[z] = yb + (size_t)z * O; P.r[z] = 0;
                    }
                    okb = bd_gemv_batch_launch(P, nb, fmt, g_tab, I, O, rw, gq, 1, g_smem, 0);
                }
                cudaDeviceSynchronize(); double dt = (now() - t0) / 40;
                if (dt < best) best = dt;
            }
            if (okb) printf("  %-8s [%6d x %5d] x %d experts batched: %.1f us (%.0f GB/s)\n", ref_name(t), O, I, nb, best * 1e6,
                            (double)mb * nb / best / 1e9);
            else printf("  %-8s batched: not taken\n", ref_name(t));
            cudaFree(yb);
        }
        if (wb != wd) cudaFree(wb);
    }
out:
    cudaFree(wd); cudaFree(xd); cudaFree(yd);
    free(w); free(x); free(one); free(got);
}

/* the CPU's integer form of row r (type t, n inputs) against x quantized (xq, dx, xs), in double */
static double ref_dot(int t, const uint8_t *r, int n, const int8_t *xq, const float *dx, const int32_t *xs) {
    static int8_t w8[16384]; static float sw[1024], mw[1024];
    if (ref_unpack(t, r, n, w8, sw, mw)) return NAN;
    double acc = 0;
    for (int b = 0; b < n / 32; b++) {
        double s0 = 0, s1 = 0;
        for (int i = 0; i < 16; i++) s0 += w8[32 * b + i] * xq[32 * b + i];
        for (int i = 16; i < 32; i++) s1 += w8[32 * b + i] * xq[32 * b + i];
        acc += (double)dx[b] * ((double)sw[2 * b] * s0 + (double)sw[2 * b + 1] * s1 - (double)mw[2 * b] * xs[2 * b] - (double)mw[2 * b + 1] * xs[2 * b + 1]);
    }
    return acc;
}
/* the dequantized row r (type t, n inputs) against x, in double */
static double ref_fdot(int t, const uint8_t *r, int n, const float *x) {
    static float deq[16384];
    if (ref_dequant(t, r, deq, n)) return NAN;
    double acc = 0;
    for (int i = 0; i < n; i++) acc += (double)deq[i] * x[i];
    return acc;
}
/* The chain's routed experts (coli_cuda_moe_async) of a GGUF: E experts of gate/up type tg
 * and down type td, S rows routed to K of them: up to 8 rows (the GEMV kernels) against the
 * CPU's integer form (each row quantized, then the hidden row quantized for down), more (a prompt
 * chunk's, the sorted f16 tiles) against the dequantized rows. */
static void check_moe(int tg, int td, int S, int K, int E, int D, int I) {
    long rg = ref_row_bytes(tg, D), rd = ref_row_bytes(td, I);
    if (rg <= 0 || rd <= 0) return;
    int bg = ref_block_bytes(tg), bdb = ref_block_bytes(td);
    size_t gb = (size_t)rg * I, db = (size_t)rd * D;
    uint8_t *G = (uint8_t *)malloc(gb * E), *U = (uint8_t *)malloc(gb * E), *Dn = (uint8_t *)malloc(db * E);
    for (size_t i = 0; i < gb * E; i++) { G[i] = (uint8_t)rnd(); U[i] = (uint8_t)rnd(); }
    for (size_t i = 0; i < db * E; i++) Dn[i] = (uint8_t)rnd();
    for (int e = 0; e < E; e++) {
        for (int o = 0; o < I; o++) for (long b = 0; b + bg <= rg; b += bg) { bd_fix(tg, G + e * gb + o * rg + b); bd_fix(tg, U + e * gb + o * rg + b); }
        for (int o = 0; o < D; o++) for (long b = 0; b + bdb <= rd; b += bdb) bd_fix(td, Dn + e * db + o * rd + b);
    }
    ColiCudaTensor **tt = (ColiCudaTensor **)calloc((size_t)3 * E, sizeof *tt);
    CcExpert *tab = (CcExpert *)calloc((size_t)E, sizeof *tab);
    int ok = 1;
    for (int e = 0; e < E && ok; e++) {
        ok = coli_cuda_tensor_upload(&tt[3 * e], G + e * gb, NULL, 100 + tg, D, I, 0) && coli_cuda_tensor_upload(&tt[3 * e + 1], U + e * gb, NULL, 100 + tg, D, I, 0) &&
             coli_cuda_tensor_upload(&tt[3 * e + 2], Dn + e * db, NULL, 100 + td, I, D, 0);
        const float *sc;
        int gsz;
        ok = ok && coli_cuda_tensor_dev(tt[3 * e], &tab[e].g, &sc, &gsz) && coli_cuda_tensor_dev(tt[3 * e + 1], &tab[e].u, &sc, &gsz) &&
             coli_cuda_tensor_dev(tt[3 * e + 2], &tab[e].d, &sc, &gsz);
    }
    float *x = (float *)malloc((size_t)S * D * 4), *w = (float *)malloc((size_t)S * K * 4), *y = (float *)malloc((size_t)S * D * 4);
    int *ids = (int *)malloc((size_t)S * K * 4);
    /* random K-quant blocks: the hidden rows of an x of 1e-4 run past f16's range in the tiles
     * (an operand held to 65504), a tenth keeps them in it, as test_vk_chain's moe rows do */
    for (int i = 0; i < S * D; i++) x[i] = ((int)(rnd() % 20001) - 10000) * (S > 8 ? 1e-5f : 1e-4f);
    for (int s = 0; s < S; s++)
        for (int k = 0; k < K; k++) {
            int e;
            do { e = (int)(rnd() % E); int dup = 0; for (int j = 0; j < k; j++) dup |= ids[s * K + j] == e; if (!dup) break; } while (1);
            ids[s * K + k] = e; w[s * K + k] = (float)(1 + rnd() % 100) / 100.f;
        }
    if (S > 1) ids[K + 1] = -1;   /* a slot no expert holds adds nothing */
    CcExpert *dtab; float *dx_, *dw, *dy, *dh; int *di;
    size_t hf = cc_moe_hid_floats(S, K, D, I, E);
    cudaMalloc(&dtab, (size_t)E * sizeof *tab); cudaMalloc(&dx_, (size_t)S * D * 4); cudaMalloc(&dw, (size_t)S * K * 4);
    cudaMalloc(&dy, (size_t)S * D * 4); cudaMalloc(&dh, hf * 4); cudaMalloc(&di, (size_t)S * K * 4);
    cudaMemcpy(dtab, tab, (size_t)E * sizeof *tab, cudaMemcpyHostToDevice); cudaMemcpy(dx_, x, (size_t)S * D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w, (size_t)S * K * 4, cudaMemcpyHostToDevice); cudaMemcpy(di, ids, (size_t)S * K * 4, cudaMemcpyHostToDevice);
    CcMoe mp = {};
    mp.S = S; mp.K = K; mp.D = D; mp.I = I; mp.fmt = 100 + tg; mp.fmt_d = 100 + td; mp.parts = 3; mp.E = E;
    mp.x_row = D; mp.i_row = K; mp.w_row = K; mp.y_row = D; mp.h_off = -1;
    ok = ok && coli_cuda_moe_async(0, dtab, dx_, di, dw, dh, dy, NULL, &mp, NULL) && cudaDeviceSynchronize() == cudaSuccess;
    cudaMemcpy(y, dy, (size_t)S * D * 4, cudaMemcpyDeviceToHost);
    double worst = 0;
    long n_off = 0;   /* rows with an output past 1e-4 of the reference */
    /* a prompt chunk's i-quants on the int8 tensor cores (hcm_moe's i8 path): x and the hidden rows quantized as the
     * CPU's integer form does it, so against that form */
    const char *i8e = getenv("COLI_CUDA_MOE_IQ8");
    auto i8t = [](int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 12 || t == 29; };
    const int intref = S <= 8 || (!(i8e && *i8e == '0') && i8t(tg) && i8t(td) && D % 256 == 0 && I % 256 == 0 && rg % 4 == 0 && rd % 4 == 0);
    if (ok) {
        int8_t *xq = (int8_t *)malloc(16384); float *dxs = (float *)malloc(4096); int32_t *xss = (int32_t *)malloc(4096);
        float *h = (float *)malloc((size_t)I * 4);
        for (int s = 0; s < S; s++) {
            double *ref = (double *)calloc((size_t)D, sizeof(double)), *mag = (double *)calloc((size_t)D, sizeof(double));
            for (int k = 0; k < K; k++) {
                int e = ids[s * K + k];
                if (e < 0) continue;
                if (intref) {   /* the GEMV kernels (and the int8 tiles): the CPU's integer form, row and hidden row quantized */
                    ref_quant(x + (size_t)s * D, D, xq, dxs, xss);
                    for (int o = 0; o < I; o++) {
                        double g = ref_dot(tg, G + e * gb + o * rg, D, xq, dxs, xss), u = ref_dot(tg, U + e * gb + o * rg, D, xq, dxs, xss);
                        h[o] = (float)(g / (1 + exp(-g)) * u);
                    }
                    ref_quant(h, I, xq, dxs, xss);
                    for (int o = 0; o < D; o++) {
                        double v = ref_dot(td, Dn + e * db + o * rd, I, xq, dxs, xss);
                        ref[o] += w[s * K + k] * v; mag[o] += fabs(w[s * K + k] * v);
                    }
                } else {        /* the f16 tiles: the dequantized rows in double, nothing quantized */
                    for (int o = 0; o < I; o++) {
                        double g = ref_fdot(tg, G + e * gb + o * rg, D, x + (size_t)s * D), u = ref_fdot(tg, U + e * gb + o * rg, D, x + (size_t)s * D);
                        h[o] = (float)(g / (1 + exp(-g)) * u);
                    }
                    for (int o = 0; o < D; o++) {
                        double v = ref_fdot(td, Dn + e * db + o * rd, I, h);
                        ref[o] += w[s * K + k] * v; mag[o] += fabs(w[s * K + k] * v);
                    }
                }
            }
            int off = 0;
            for (int o = 0; o < D; o++) {
                double e = fabs(y[(size_t)s * D + o] - ref[o]) / (mag[o] + 1e-3);
                if (!(e <= worst)) worst = e;
                off |= !(e <= 1e-4);
            }
            n_off += off;
            free(ref); free(mag);
        }
        free(xq); free(dxs); free(xss); free(h);
    }
    /* past 8 rows the f16 tiles; the int8 tiles' hidden rows in float, the reference's in double: a code of one of
     * S*K*I may round the other way (one step of its block's scale), which moves its row's every output (a few e-3 of
     * their magnitudes); the other rows within 1e-4 (1e-6 as a rule). Measured: 0 to 9 rows of 40 and 300. */
    const int i8rows = intref && S > 8;
    double tol = S > 8 && !intref ? 1e-2 : i8rows ? 1e-2 : 2e-3;
    if (i8rows && n_off > 2 + S / 25) { printf("FAIL moe %s/%s S %d: %ld rows past 1e-4 of the integer form\n", ref_name(tg), ref_name(td), S, n_off); fails++; }
    else if (i8rows) printf("moe %-7s/%-7s S %d: %ld rows past 1e-4 of the integer form (a hidden code rounded the other way)\n", ref_name(tg), ref_name(td), S, n_off);
    /* the same experts, the odd ones in page-locked host memory the device reads over the bus
     * (CcExpert.host: an engine's host pool, gate, up and down from 256-byte boundaries): read
     * there, copied to a staging first (coli_cuda_moe_stage), and with a staging of one place
     * (the rest read where they are); each the bits of the run from device memory */
    if (ok && S <= 8) {
        size_t rgw = ((size_t)rg + 3) / 4 * 4, rdw = ((size_t)rd + 3) / 4 * 4;
        size_t gpad = ((size_t)I * rgw + 255) / 256 * 256, slot = (2 * gpad + (size_t)D * rdw + 255) / 256 * 256;
        char *hp = NULL, *dp = NULL, *stg = NULL;
        CcExpert *htab = (CcExpert *)malloc((size_t)E * sizeof *htab), *dtab2 = NULL;
        float *y2 = (float *)malloc((size_t)S * D * 4);
        int hok = htab && y2 && cudaHostAlloc((void **)&hp, slot * E, cudaHostAllocMapped) == cudaSuccess &&
                  cudaHostGetDevicePointer((void **)&dp, hp, 0) == cudaSuccess && cudaMalloc(&stg, CC_MOE_STAGE_MAP + 4 * slot) == cudaSuccess &&
                  cudaMalloc(&dtab2, (size_t)E * sizeof *htab) == cudaSuccess;
        if (hok) {
            memcpy(htab, tab, (size_t)E * sizeof *htab);
            memset(hp, 0, slot * E);
            for (int e = 1; e < E; e += 2) {
                char *b = hp + (size_t)e * slot;
                for (int o = 0; o < I; o++) { memcpy(b + o * rgw, G + e * gb + o * rg, (size_t)rg); memcpy(b + gpad + o * rgw, U + e * gb + o * rg, (size_t)rg); }
                for (int o = 0; o < D; o++) memcpy(b + 2 * gpad + o * rdw, Dn + e * db + o * rd, (size_t)rd);
                htab[e].g = dp + (size_t)e * slot; htab[e].u = dp + (size_t)e * slot + gpad; htab[e].d = dp + (size_t)e * slot + 2 * gpad; htab[e].host = 1;
            }
            hok = cudaMemcpy(dtab2, htab, (size_t)E * sizeof *htab, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        static const char *how[3] = {"read over the bus", "staged (4 places)", "staged (1 place)"};
        for (int md = 0; md < 3; md++) {
            int same = hok && coli_cuda_moe_stage(0, md ? stg : NULL, slot, md == 1 ? 4 : 1) && cudaMemset(dy, 0, (size_t)S * D * 4) == cudaSuccess &&
                       coli_cuda_moe_async(0, dtab2, dx_, di, dw, dh, dy, NULL, &mp, NULL) && cudaDeviceSynchronize() == cudaSuccess &&
                       cudaMemcpy(y2, dy, (size_t)S * D * 4, cudaMemcpyDeviceToHost) == cudaSuccess && !memcmp(y2, y, (size_t)S * D * 4);
            if (!same) { printf("FAIL moe %s/%s S %d: the host's experts %s differ from the device's\n", ref_name(tg), ref_name(td), S, how[md]); fails++; }
        }
        if (hok) printf("moe %-7s/%-7s S %d: the host's experts read over the bus, staged, one place staged: the device's bits\n", ref_name(tg), ref_name(td), S);
        coli_cuda_moe_stage(0, NULL, 0, 0);
        if (hp) cudaFreeHost(hp);
        cudaFree(stg); cudaFree(dtab2); free(htab); free(y2);
    }
    /* a prompt chunk's two lanes (CcMoe.lay_S): the sums of its first third of rows and of the
     * rest apart, over the parts 1 above (one call for the chunk's rows), each the chunk's bits */
    if (ok && S > 8) {
        const int r0 = S / 3;
        float *dy2 = NULL, *y2 = (float *)malloc((size_t)S * D * 4);
        CcMoe la = mp, lb = mp;
        la.parts = lb.parts = 2; la.S = r0; la.lay_S = lb.lay_S = S; lb.S = S - r0; lb.lay_s0 = r0;
        lb.i_off = r0 * K; lb.w_off = r0 * K; lb.y_off = r0 * D;
        int lok = y2 && cudaMalloc(&dy2, (size_t)S * D * 4) == cudaSuccess && coli_cuda_moe_async(0, dtab, NULL, di, dw, dh, dy2, NULL, &la, NULL) &&
                  coli_cuda_moe_async(0, dtab, NULL, di, dw, dh, dy2, NULL, &lb, NULL) && cudaDeviceSynchronize() == cudaSuccess &&
                  cudaMemcpy(y2, dy2, (size_t)S * D * 4, cudaMemcpyDeviceToHost) == cudaSuccess && !memcmp(y2, y, (size_t)S * D * 4);
        CcMoe bad = mp; bad.lay_S = S + 4;   /* a parts 1 over another layout: refused */
        lok = lok && !coli_cuda_moe_async(0, dtab, dx_, di, dw, dh, dy2, NULL, &bad, NULL);
        if (!lok) { printf("FAIL moe %s/%s S %d: the lanes' sums (lay_S) differ from the chunk's\n", ref_name(tg), ref_name(td), S); fails++; }
        else printf("moe %-7s/%-7s S %d: two lanes' sums over the chunk's parts 1, the chunk's bits\n", ref_name(tg), ref_name(td), S);
        cudaFree(dy2); free(y2);
    }
    /* the tier's expert groups (coli_cuda_expert_group: the frame's kernels, a row a slot, K 1)
     * on row 0's experts, each expert's down output against the CPU's integer form */
    if (ok && S == 1) {
        ColiCudaTensor *gg[32], *uu[32], *dd[32]; int rr[32], cnt = 0;
        for (int k = 0; k < K; k++) { int e = ids[k]; if (e < 0) continue; gg[cnt] = tt[3 * e]; uu[cnt] = tt[3 * e + 1]; dd[cnt] = tt[3 * e + 2]; rr[cnt++] = 1; }
        float *xr = (float *)malloc((size_t)cnt * D * 4), *yr = (float *)malloc((size_t)cnt * D * 4);
        for (int c = 0; c < cnt; c++) memcpy(xr + (size_t)c * D, x, (size_t)D * 4);
        int okg = coli_cuda_expert_group(gg, uu, dd, rr, cnt, yr, xr);
        int8_t *xq = (int8_t *)malloc(16384); float *dxs = (float *)malloc(4096), *h = (float *)malloc((size_t)I * 4); int32_t *xss = (int32_t *)malloc(4096);
        double gw = 0;
        for (int c = 0, k = 0; okg && k < K; k++) {
            int e = ids[k]; if (e < 0) continue;
            ref_quant(x, D, xq, dxs, xss);
            for (int o = 0; o < I; o++) {
                double g = ref_dot(tg, G + e * gb + o * rg, D, xq, dxs, xss), u = ref_dot(tg, U + e * gb + o * rg, D, xq, dxs, xss);
                h[o] = (float)(g / (1 + exp(-g)) * u);
            }
            ref_quant(h, I, xq, dxs, xss);
            double vmax = 1e-6, emax = 0;   /* to the expert's largest output */
            for (int o = 0; o < D; o++) {
                double v = ref_dot(td, Dn + e * db + o * rd, I, xq, dxs, xss), er = fabs(yr[(size_t)c * D + o] - v);
                if (fabs(v) > vmax) vmax = fabs(v);
                if (!(er <= emax)) emax = er;
            }
            if (!(emax / vmax <= gw)) gw = emax / vmax;
            c++;
        }
        if (!okg || !(gw <= 1e-5)) { printf("FAIL moe group %s/%s: %s %.3g\n", ref_name(tg), ref_name(td), okg ? "off by" : "the group failed", gw); fails++; }
        else printf("moe group %-7s/%-7s %d experts: within %.2g of the CPU's integer form\n", ref_name(tg), ref_name(td), cnt, gw);
        free(xr); free(yr); free(xq); free(dxs); free(h); free(xss);
    }
    if (!ok || !(worst <= tol)) { printf("FAIL moe %s/%s S %d K %d E %d [%d x %d]: %s %.3g\n", ref_name(tg), ref_name(td), S, K, E, D, I, ok ? "off by" : "the call failed", worst); fails++; }
    else printf("moe %-7s/%-7s S %d K %d E %d [%d x %d]: within %.2g of the %s\n", ref_name(tg), ref_name(td), S, K, E, D, I, worst,
                !intref ? "dequantized rows (f16 tiles)" : S > 8 ? "CPU's integer form (int8 tiles)" : "CPU's integer form");
    cudaFree(dtab); cudaFree(dx_); cudaFree(dw); cudaFree(dy); cudaFree(dh); cudaFree(di);
    for (int i = 0; i < 3 * E; i++) if (tt[i]) coli_cuda_tensor_free(tt[i]);
    free(tt); free(tab); free(G); free(U); free(Dn); free(x); free(w); free(y); free(ids);
}

/* Inkling-2's experts in the chain's frame (cuda_chain.h's CC_INK2_MOE): SiTU-GLU (CcMoe.act 1, caps act_a
 * and act_b) and each expert's scales outside its blocks (esc_off: a GGUF's NVFP4 layers, gate's and up's one
 * number, down's), a decode step's S rows against the CPU's integer form with those scales applied as
 * ink_vk_moe applies them (gate and up's outputs times the first, down's times the second); NVFP4 (40) through
 * its integer step (bdi_moe_has). A prompt chunk's rows (S past CC_MOE_FRAME_ROWS, CC_INK2_MOE_ROWS) go
 * through the f16 tiles with the same activation and scales (hcg_epi_glu), against the dequantized rows. */
static void check_moe_ink2(int tg, int td, int S, int K, int E, int D, int I, int esc, int act = 1) {
    long rg = ref_row_bytes(tg, D), rd = ref_row_bytes(td, I);
    if (rg <= 0 || rd <= 0) return;
    int bg = ref_block_bytes(tg), bdb = ref_block_bytes(td);
    size_t gb = (size_t)rg * I, db = (size_t)rd * D;
    uint8_t *G = (uint8_t *)malloc(gb * E), *U = (uint8_t *)malloc(gb * E), *Dn = (uint8_t *)malloc(db * E);
    for (size_t i = 0; i < gb * E; i++) { G[i] = (uint8_t)rnd(); U[i] = (uint8_t)rnd(); }
    for (size_t i = 0; i < db * E; i++) Dn[i] = (uint8_t)rnd();
    /* NVFP4's scale bytes held to E4M3 exponents 2..4 (about 0.016 to 0.12): random ones up to 240 saturate the caps */
    auto fixb = [&](int t, uint8_t *b) { bd_fix(t, b); if (t == 40) for (int j = 0; j < 4; j++) b[j] = (uint8_t)(((2 + rnd() % 3) << 3) | (rnd() & 7)); };
    for (int e = 0; e < E; e++) {
        for (int o = 0; o < I; o++) for (long b = 0; b + bg <= rg; b += bg) { fixb(tg, G + e * gb + o * rg + b); fixb(tg, U + e * gb + o * rg + b); }
        for (int o = 0; o < D; o++) for (long b = 0; b + bdb <= rd; b += bdb) fixb(td, Dn + e * db + o * rd + b);
    }
    ColiCudaTensor **tt = (ColiCudaTensor **)calloc((size_t)3 * E, sizeof *tt);
    const size_t esc_off = ((size_t)E * sizeof(CcExpert) + 255) / 256 * 256;
    char *htab = (char *)calloc(esc_off + (size_t)E * 8, 1);
    CcExpert *tab = (CcExpert *)htab;
    float *es = (float *)(htab + esc_off);
    int ok = htab != NULL;
    for (int e = 0; e < E && ok; e++) {
        ok = coli_cuda_tensor_upload(&tt[3 * e], G + e * gb, NULL, 100 + tg, D, I, 0) && coli_cuda_tensor_upload(&tt[3 * e + 1], U + e * gb, NULL, 100 + tg, D, I, 0) &&
             coli_cuda_tensor_upload(&tt[3 * e + 2], Dn + e * db, NULL, 100 + td, I, D, 0);
        const float *sc; int gsz;
        ok = ok && coli_cuda_tensor_dev(tt[3 * e], &tab[e].g, &sc, &gsz) && coli_cuda_tensor_dev(tt[3 * e + 1], &tab[e].u, &sc, &gsz) &&
             coli_cuda_tensor_dev(tt[3 * e + 2], &tab[e].d, &sc, &gsz);
        es[2 * e] = esc ? 0.5f + (float)(rnd() % 1000) / 1000.f : 1.f; es[2 * e + 1] = esc ? 0.5f + (float)(rnd() % 1000) / 1000.f : 1.f;
    }
    const float ca = 7.f, cb = 9.f;   /* the caps: in reach of these rows' gate and up */
    const float cl = 3.f;   /* act 2's limit (GLM-5.3's clamped SwiGLU), under some of these rows' gate and up */
    auto glu = [&](double g, double u) -> double {
        if (act == 2) { g = fmin(g, (double)cl); u = fmin(fmax(u, -(double)cl), (double)cl); return g / (1 + exp(-g)) * u; }
        return ca * tanh(g / ca) / (1 + exp(-g)) * cb * tanh(u / cb);
    };
    float *x = (float *)malloc((size_t)S * D * 4), *w = (float *)malloc((size_t)S * K * 4), *y = (float *)malloc((size_t)S * D * 4);
    int *ids = (int *)malloc((size_t)S * K * 4);
    for (int i = 0; i < S * D; i++) x[i] = ((int)(rnd() % 20001) - 10000) * (S > 8 ? 1e-5f : 1e-4f);   /* the tiles' f16 range */
    for (int s = 0; s < S; s++)
        for (int k = 0; k < K; k++) {
            int e;
            do { e = (int)(rnd() % E); int dup = 0; for (int j = 0; j < k; j++) dup |= ids[s * K + j] == e; if (!dup) break; } while (1);
            ids[s * K + k] = e; w[s * K + k] = (float)(1 + rnd() % 100) / 100.f;
        }
    if (S > 1) ids[K + 1] = -1;
    char *dtab; float *dx_, *dw, *dy, *dh; int *di;
    size_t hf = cc_moe_hid_floats(S, K, D, I, E);
    cudaMalloc(&dtab, esc_off + (size_t)E * 8); cudaMalloc(&dx_, (size_t)S * D * 4); cudaMalloc(&dw, (size_t)S * K * 4);
    cudaMalloc(&dy, (size_t)S * D * 4); cudaMalloc(&dh, hf * 4); cudaMalloc(&di, (size_t)S * K * 4);
    cudaMemcpy(dtab, htab, esc_off + (size_t)E * 8, cudaMemcpyHostToDevice); cudaMemcpy(dx_, x, (size_t)S * D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w, (size_t)S * K * 4, cudaMemcpyHostToDevice); cudaMemcpy(di, ids, (size_t)S * K * 4, cudaMemcpyHostToDevice);
    CcMoe mp = {};
    mp.S = S; mp.K = K; mp.D = D; mp.I = I; mp.fmt = 100 + tg; mp.fmt_d = 100 + td; mp.parts = 3; mp.E = E; mp.act = act;
    mp.x_row = D; mp.i_row = K; mp.w_row = K; mp.y_row = D; mp.h_off = -1; mp.esc_off = esc ? (int)esc_off : 0;
    mp.act_a = act == 2 ? cl : ca; mp.act_b = act == 2 ? 0.f : cb;
    ok = ok && coli_cuda_moe_async(0, (const CcExpert *)dtab, dx_, di, dw, dh, dy, NULL, &mp, NULL) && cudaDeviceSynchronize() == cudaSuccess;
    cudaMemcpy(y, dy, (size_t)S * D * 4, cudaMemcpyDeviceToHost);
    /* a decode step's single row of NVFP4 experts (COLI_CUDA_MOE_NV4, on): x and the hidden row in half, nothing
     * quantized to int8, so against the dequantized rows */
    const char *nv4e = getenv("COLI_CUDA_MOE_NV4");
    const int nv4 = S == 1 && tg == 40 && td == 40 && act == 1 && D % 64 == 0 && I % 64 == 0 && !(nv4e && *nv4e == '0');
    /* a prompt chunk's NVFP4 rows on Blackwell's FP4 tensor cores (cuda_fp4.cu, when linked in and the card runs it):
     * x and the hidden rows quantized to FP4 as it does, so against that (each value code * scale * row scale) */
    const int fp4 = S > CC_MOE_FRAME_ROWS && g_fp4 && g_fp4->able(&mp);
    auto e4m3r = [](float v) -> float { if (!(v > 0.f)) return 0.f; const __nv_fp8_e4m3 f(fminf(v, 448.f)); return (float)f; };
    auto e2m1r = [](float v) -> float {   /* to nearest, ties to the even code, at most 6 */
        static const float t[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        const float a = fabsf(v);
        int b = 0;
        for (int i = 1; i < 8; i++) { const float d = fabsf(a - t[i]), bd = fabsf(a - t[b]); if (d < bd || (d == bd && !(i & 1))) b = i; }
        return v < 0.f ? -t[b] : t[b];
    };
    auto fq = [&](const float *v, int n, float gfix, float *o) {   /* gfix 0: the row's own scale */
        float am = 0.f;
        for (int i = 0; i < n; i++) am = fmaxf(am, fabsf(v[i]));
        const float gg = gfix > 0.f ? gfix : am * (1.f / (6.f * 448.f)), inv6g = gg > 0.f ? 1.f / (gg * 6.f) : 0.f;
        for (int q = 0; q < n / 16; q++) {
            float as = 0.f;
            for (int i = 0; i < 16; i++) as = fmaxf(as, fabsf(v[16 * q + i]));
            const float sc = e4m3r(as * inv6g), den = gg * sc, inv = den > 0.f ? 1.f / den : 0.f;
            for (int i = 0; i < 16; i++) o[16 * q + i] = e2m1r(v[16 * q + i] * inv) * sc * gg;
        }
    };
    double worst = 0;
    long n_off = 0;   /* FP4: rows with an output past 1e-4 of the reference */
    if (ok) {
        int8_t *xq = (int8_t *)malloc(16384); float *dxs = (float *)malloc(4096), *h = (float *)malloc((size_t)I * 4); int32_t *xss = (int32_t *)malloc(4096);
        for (int s = 0; s < S; s++) {
            double *ref = (double *)calloc((size_t)D, sizeof(double)), *mag = (double *)calloc((size_t)D, sizeof(double));
            for (int k = 0; k < K; k++) {
                int e = ids[s * K + k];
                if (e < 0) continue;
                if (fp4) {   /* the FP4 tensor cores: x and the hidden row quantized to FP4, the weights exact */
                    std::vector<float> xq4((size_t)D), hq4((size_t)I);
                    fq(x + (size_t)s * D, D, 0.f, xq4.data());
                    for (int o = 0; o < I; o++) {
                        double g = es[2 * e] * ref_fdot(tg, G + e * gb + o * rg, D, xq4.data()), u = es[2 * e] * ref_fdot(tg, U + e * gb + o * rg, D, xq4.data());
                        h[o] = (float)glu(g, u);
                    }
                    fq(h, I, ca * cb / (6.f * 448.f), hq4.data());
                    for (int o = 0; o < D; o++) {
                        double v = es[2 * e + 1] * ref_fdot(td, Dn + e * db + o * rd, I, hq4.data());
                        ref[o] += w[s * K + k] * v; mag[o] += fabs(w[s * K + k] * v);
                    }
                } else if (S <= 8 && !nv4) {   /* the GEMV kernels: the CPU's integer form, row and hidden row quantized */
                    ref_quant(x + (size_t)s * D, D, xq, dxs, xss);
                    for (int o = 0; o < I; o++) {
                        double g = es[2 * e] * ref_dot(tg, G + e * gb + o * rg, D, xq, dxs, xss), u = es[2 * e] * ref_dot(tg, U + e * gb + o * rg, D, xq, dxs, xss);
                        h[o] = (float)glu(g, u);
                    }
                    ref_quant(h, I, xq, dxs, xss);
                    for (int o = 0; o < D; o++) {
                        double v = es[2 * e + 1] * ref_dot(td, Dn + e * db + o * rd, I, xq, dxs, xss);
                        ref[o] += w[s * K + k] * v; mag[o] += fabs(w[s * K + k] * v);
                    }
                } else {        /* the f16 tiles: the dequantized rows in double, nothing quantized */
                    for (int o = 0; o < I; o++) {
                        double g = es[2 * e] * ref_fdot(tg, G + e * gb + o * rg, D, x + (size_t)s * D);
                        double u = es[2 * e] * ref_fdot(tg, U + e * gb + o * rg, D, x + (size_t)s * D);
                        h[o] = (float)glu(g, u);
                    }
                    for (int o = 0; o < D; o++) {
                        double v = es[2 * e + 1] * ref_fdot(td, Dn + e * db + o * rd, I, h);
                        ref[o] += w[s * K + k] * v; mag[o] += fabs(w[s * K + k] * v);
                    }
                }
            }
            int off = 0;
            for (int o = 0; o < D; o++) {
                double e = fabs(y[(size_t)s * D + o] - ref[o]) / (mag[o] + 1e-3);
                if (!(e <= worst)) worst = e;
                off |= !(e <= 1e-4);
            }
            n_off += off;
            free(ref); free(mag);
        }
        free(xq); free(dxs); free(h); free(xss);
    }
    /* FP4: the device's hidden values in float, the reference's in double: one of S * K * I on a code's boundary may
     * round the other way (one step of its group's scale), which moves its row's every output by a few e-3 of their
     * magnitudes; the other rows within 1e-4 (1e-7 as a rule), as the int8 tiles' hidden codes (check_moe) */
    if (fp4 && ok && n_off > 0 && n_off <= 2 + S / 25) {
        printf("moe SiTU %-7s/%-7s S %d K %d%s: %ld rows past 1e-4 of the FP4 rows (the FP4 tensor cores; a hidden code rounded the other way)\n",
               ref_name(tg), ref_name(td), S, K, esc ? ", the scales outside the blocks" : "", n_off);
        worst = 0;
    }
    const double tol = fp4 ? 2e-3 : S > 8 || nv4 ? 1e-2 : 2e-3;   /* past 8 rows the f16 tiles; the half sums of the NVFP4 row */
    if (fp4 && n_off > 2 + S / 25) worst = fmax(worst, 1.0);
    if (!ok || !(worst <= tol))
        { printf("FAIL moe %s %s/%s S %d%s: %s %.3g\n", act == 2 ? "clamped" : "SiTU", ref_name(tg), ref_name(td), S, esc ? " with scales" : "", ok ? "off by" : "the call failed", worst); fails++; }
    else printf("moe %s %-7s/%-7s S %d K %d%s: within %.2g of the %s\n", act == 2 ? "clamped" : "SiTU", ref_name(tg), ref_name(td), S, K,
                esc ? ", the scales outside the blocks" : "", worst, fp4 ? "FP4 rows (the FP4 tensor cores)" : S > 8 ? "dequantized rows (f16 tiles)" : nv4 ? "dequantized rows (the NVFP4 row's half sums)" : "CPU's integer form");
    cudaFree(dtab); cudaFree(dx_); cudaFree(dw); cudaFree(dy); cudaFree(dh); cudaFree(di);
    for (int i = 0; i < 3 * E; i++) if (tt[i]) coli_cuda_tensor_free(tt[i]);
    free(tt); free(htab); free(G); free(U); free(Dn); free(x); free(w); free(y); free(ids);
}

/* BENCH_MOE: a prompt chunk's routed experts through the f16 tiles, timed: E experts of tg/tg/td with
 * random blocks, S rows of K distinct routes, parts 1 and 2 (the tiles and the sum), ms a call */
static void check_ok(int ok, const char *what) { if (ok) printf("  %s\n", what); else { printf("FAIL %s\n", what); fails++; } }
/* check: no timing; the rows through coli_cuda_moe_cols_async at slices of 128, 896 and all of D
 * outputs against one coli_cuda_moe_async of parts 3, to the bit */
static void bench_moe(int tg, int td, int S, int K, int E, int D, int I, int reps, int check = 0) {
    long rg = ref_row_bytes(tg, D), rd = ref_row_bytes(td, I);
    if (rg <= 0 || rd <= 0) return;
    int bg = ref_block_bytes(tg), bdb = ref_block_bytes(td);
    size_t gb = (size_t)rg * I, db = (size_t)rd * D;
    uint8_t *G = (uint8_t *)malloc(gb), *U = (uint8_t *)malloc(gb), *Dn = (uint8_t *)malloc(db);
    ColiCudaTensor **tt = (ColiCudaTensor **)calloc((size_t)3 * E, sizeof *tt);
    CcExpert *tab = (CcExpert *)calloc((size_t)E, sizeof *tab);
    int ok = 1;
    for (int e = 0; e < E && ok; e++) {   /* each expert its own random blocks */
        for (size_t i = 0; i < gb; i++) { G[i] = (uint8_t)rnd(); U[i] = (uint8_t)rnd(); }
        for (size_t i = 0; i < db; i++) Dn[i] = (uint8_t)rnd();
        for (int o = 0; o < I; o++) for (long b = 0; b + bg <= rg; b += bg) { bd_fix(tg, G + o * rg + b); bd_fix(tg, U + o * rg + b); }
        for (int o = 0; o < D; o++) for (long b = 0; b + bdb <= rd; b += bdb) bd_fix(td, Dn + o * rd + b);
        ok = coli_cuda_tensor_upload(&tt[3 * e], G, NULL, 100 + tg, D, I, 0) && coli_cuda_tensor_upload(&tt[3 * e + 1], U, NULL, 100 + tg, D, I, 0) &&
             coli_cuda_tensor_upload(&tt[3 * e + 2], Dn, NULL, 100 + td, I, D, 0);
        const float *sc; int gsz;
        ok = ok && coli_cuda_tensor_dev(tt[3 * e], &tab[e].g, &sc, &gsz) && coli_cuda_tensor_dev(tt[3 * e + 1], &tab[e].u, &sc, &gsz) &&
             coli_cuda_tensor_dev(tt[3 * e + 2], &tab[e].d, &sc, &gsz);
    }
    float *x = (float *)malloc((size_t)S * D * 4), *w = (float *)malloc((size_t)S * K * 4);
    int *ids = (int *)malloc((size_t)S * K * 4);
    for (size_t i = 0; i < (size_t)S * D; i++) x[i] = ((int)(rnd() % 20001) - 10000) * 1e-5f;
    for (int s = 0; s < S; s++)
        for (int k = 0; k < K; k++) {
            int e;
            do { e = (int)(rnd() % E); int dup = 0; for (int j = 0; j < k; j++) dup |= ids[s * K + j] == e; if (!dup) break; } while (1);
            ids[s * K + k] = e; w[s * K + k] = (float)(1 + rnd() % 100) / 100.f;
        }
    CcExpert *dtab; float *dx_, *dw, *dy, *dh; int *di;
    size_t hf = cc_moe_hid_floats(S, K, D, I, E);
    cudaMalloc(&dtab, (size_t)E * sizeof *tab); cudaMalloc(&dx_, (size_t)S * D * 4); cudaMalloc(&dw, (size_t)S * K * 4);
    cudaMalloc(&dy, (size_t)S * D * 4); cudaMalloc(&dh, hf * 4); cudaMalloc(&di, (size_t)S * K * 4);
    cudaMemcpy(dtab, tab, (size_t)E * sizeof *tab, cudaMemcpyHostToDevice); cudaMemcpy(dx_, x, (size_t)S * D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w, (size_t)S * K * 4, cudaMemcpyHostToDevice); cudaMemcpy(di, ids, (size_t)S * K * 4, cudaMemcpyHostToDevice);
    CcMoe mp = {};
    mp.S = S; mp.K = K; mp.D = D; mp.I = I; mp.fmt = 100 + tg; mp.fmt_d = 100 + td; mp.parts = 3; mp.E = E;
    mp.x_row = D; mp.i_row = K; mp.w_row = K; mp.y_row = D; mp.h_off = -1;
    if (check) {
        std::vector<float> ref((size_t)S * D), got((size_t)S * D);
        ok = ok && coli_cuda_moe_async(0, dtab, dx_, di, dw, dh, dy, NULL, &mp, NULL) && cudaDeviceSynchronize() == cudaSuccess &&
             cudaMemcpy(ref.data(), dy, ref.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        const int cl[3] = {128, 896, (D + 127) / 128 * 128};
        for (int c = 0; c < 3 && ok; c++) {
            const size_t need = cc_moe_hid_floats(S, K, cl[c] < D ? cl[c] : D, I, E);
            int r = need <= hf ? 1 : -2;
            cudaMemset(dy, 0xff, (size_t)S * D * 4);
            if (r == 1) r = coli_cuda_moe_cols_async(0, dtab, dx_, di, dw, dh, dy, &mp, cl[c], NULL);
            ok = r == 1 && cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            int same = ok && !memcmp(got.data(), ref.data(), got.size() * 4);
            char what[160];
            snprintf(what, sizeof what, "moe %s/%s S %d K %d E %d [%d x %d]: down by %d outputs, the bits of one call", ref_name(tg), ref_name(td),
                     S, K, E, D, I, cl[c]);
            check_ok(same, what);
        }
        CcMoe few = mp; few.S = CC_MOE_FRAME_ROWS; few.h_off = 0;
        check_ok(coli_cuda_moe_cols_async(0, dtab, dx_, di, dw, dh, dy, &few, 128, NULL) == -1, "moe_cols: host rows or a decode step's rows not taken");
        few.h_off = -1; few.S = S;
        check_ok(coli_cuda_moe_cols_async(0, dtab, dx_, di, dw, dh, dy, &few, 100, NULL) == -1, "moe_cols: a slice not of 128s not taken");
        cudaFree(dtab); cudaFree(dx_); cudaFree(dw); cudaFree(dy); cudaFree(dh); cudaFree(di);
        for (int i = 0; i < 3 * E; i++) if (tt[i]) coli_cuda_tensor_free(tt[i]);
        free(tt); free(tab); free(G); free(U); free(Dn); free(x); free(w); free(ids);
        return;
    }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int r = 0; r < 2 && ok; r++) ok = coli_cuda_moe_async(0, dtab, dx_, di, dw, dh, dy, NULL, &mp, NULL);
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    cudaEventRecord(e0);
    for (int r = 0; r < reps && ok; r++) ok = coli_cuda_moe_async(0, dtab, dx_, di, dw, dh, dy, NULL, &mp, NULL);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    const double per = ms / reps, wbytes = (double)E * (2 * gb + db), flop = 2.0 * S * K * (3.0 * D * I);
    if (!ok) { printf("FAIL bench moe %s/%s: the call failed\n", ref_name(tg), ref_name(td)); fails++; }
    else printf("BENCH moe %-7s/%-7s S %d K %d E %d [%d x %d]: %.3f ms a call, %.1f TFLOP/s, the experts %.0f MB\n",
                ref_name(tg), ref_name(td), S, K, E, D, I, per, flop / per / 1e9, wbytes / 1e6);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dtab); cudaFree(dx_); cudaFree(dw); cudaFree(dy); cudaFree(dh); cudaFree(di);
    for (int i = 0; i < 3 * E; i++) if (tt[i]) coli_cuda_tensor_free(tt[i]);
    free(tt); free(tab); free(G); free(U); free(Dn); free(x); free(w); free(ids);
}

/* bd_mmg_launch of type t at I inputs, O rows (16 outputs a block, a part one; the GEMV's 8, 16 or 32
 * classes): every row count's rows the bits of the GEMV's rows alone */
static int g_mmq;
static void check_mmq(int t, int I, int O) {
    const int SM = 8, Ss[] = {1, 2, 3, 4, 5, 6, 7, 8};
    long rb = ref_row_bytes(t, I);
    int bb = ref_block_bytes(t);
    int rw = (int)((rb + 3) / 4), fmt = 100 + t;
    uint8_t *w = (uint8_t *)calloc((size_t)O, (size_t)rw * 4);
    for (int o = 0; o < O; o++) {
        uint8_t *r = w + (size_t)o * rw * 4;
        for (long i = 0; i < rb; i++) r[i] = (uint8_t)rnd();
        for (long k = 0; k + bb <= rb; k += bb) bd_fix(t, r + k);
    }
    float *x = (float *)malloc((size_t)SM * I * 4), *x2 = (float *)malloc((size_t)SM * I * 4);
    for (int i = 0; i < SM * I; i++) { x[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f; x2[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f; }
    bd_u32 *wd; float *xd, *yd;
    cudaMalloc(&wd, (size_t)O * rw * 4); cudaMalloc(&xd, (size_t)SM * I * 4); cudaMalloc(&yd, (size_t)SM * O * 4);
    cudaMemcpy(wd, w, (size_t)O * rw * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(xd, x, (size_t)SM * I * 4, cudaMemcpyHostToDevice);
    float *one = (float *)malloc((size_t)SM * O * 4), *two = (float *)malloc((size_t)SM * O * 4), *got = (float *)malloc((size_t)SM * O * 4);
    int ok = 1;
    /* the GEMV's rows alone, of x and of x2 */
    for (int s = 0; s < SM && ok; s++) ok = bd_gemv_launch(yd + (size_t)s * O, xd + (size_t)s * I, wd, g_tab, fmt, I, O, rw, 1, g_smem, 0, 0);
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    cudaMemcpy(one, yd, (size_t)SM * O * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(xd, x2, (size_t)SM * I * 4, cudaMemcpyHostToDevice);
    for (int s = 0; s < SM && ok; s++) ok = bd_gemv_launch(yd + (size_t)s * O, xd + (size_t)s * I, wd, g_tab, fmt, I, O, rw, 1, g_smem, 0, 0);
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    cudaMemcpy(two, yd, (size_t)SM * O * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(xd, x, (size_t)SM * I * 4, cudaMemcpyHostToDevice);
    if (!ok) { printf("FAIL %s [%d x %d]: the GEMV's launch failed (%s)\n", ref_name(t), O, I, cudaGetErrorString(cudaGetLastError())); fails++; goto out; }
    for (int k = 0; k < (int)(sizeof Ss / sizeof *Ss) && ok; k++) {
        const int S = Ss[k];
        for (int rep = 0; rep < 2 && ok; rep++) {   /* twice: the scratch reused */
            cudaMemset(yd, 0, (size_t)SM * O * 4);
            int okl = bd_mmg_launch(yd, xd, wd, fmt, I, O, rw, S, 0, g_tab) && cudaDeviceSynchronize() == cudaSuccess;
            cudaMemcpy(got, yd, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
            if (!okl || memcmp(got, one, (size_t)S * O * 4)) {
                printf("FAIL %s [%d x %d]: %d rows on the tensor cores differ from the GEMV's rows alone (%s)\n", ref_name(t), O, I, S,
                       cudaGetErrorString(cudaGetLastError()));
                fails++; ok = 0;
            }
        }
    }
    if (ok) {
        /* x's quantization kept for the next matmul (the chain's word): x changed behind it, the kept
         * codes' bits (the word is the caller's promise); without the word quantized again, the new x's
         * rows' bits; with it but another row count, quantized again as well */
        const int S = 7;
        int okl = bd_mmg_launch(yd, xd, wd, fmt, I, O, rw, S, 0, g_tab) && cudaDeviceSynchronize() == cudaSuccess;
        cudaMemcpy(xd, x2, (size_t)SM * I * 4, cudaMemcpyHostToDevice);
        cudaMemset(yd, 0, (size_t)SM * O * 4);
        g_bd_x_same = 1;
        okl = okl && bd_mmg_launch(yd, xd, wd, fmt, I, O, rw, S, 0, g_tab) && cudaDeviceSynchronize() == cudaSuccess;
        g_bd_x_same = 0;
        cudaMemcpy(got, yd, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
        if (!okl || memcmp(got, one, (size_t)S * O * 4)) { printf("FAIL %s [%d x %d]: x's quantization not kept\n", ref_name(t), O, I); fails++; ok = 0; }
        okl = bd_mmg_launch(yd, xd, wd, fmt, I, O, rw, S, 0, g_tab) && cudaDeviceSynchronize() == cudaSuccess;
        cudaMemcpy(got, yd, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
        if (!okl || memcmp(got, two, (size_t)S * O * 4)) { printf("FAIL %s [%d x %d]: another x at the same address, not quantized again\n", ref_name(t), O, I); fails++; ok = 0; }
        g_bd_x_same = 1;
        okl = bd_mmg_launch(yd, xd, wd, fmt, I, O, rw, 7, 0, g_tab) && bd_mmg_launch(yd, xd, wd, fmt, I, O, rw, 4, 0, g_tab) && cudaDeviceSynchronize() == cudaSuccess;
        g_bd_x_same = 0;
        cudaMemcpy(got, yd, (size_t)4 * O * 4, cudaMemcpyDeviceToHost);
        if (!okl || memcmp(got, two, (size_t)4 * O * 4)) { printf("FAIL %s [%d x %d]: the word with another row count, other bits\n", ref_name(t), O, I); fails++; ok = 0; }
    }
    if (ok) g_mmq++;
out:
    cudaFree(wd); cudaFree(xd); cudaFree(yd);
    free(w); free(x); free(x2); free(one); free(two); free(got);
}

/* the backend's matmuls (coli_cuda_tensor_gemm_async) with the chain's word: A (6 rows, the tensor
 * cores) quantizes x; x changes; B (float rows, which quantize nothing) without the word; A with it:
 * x quantized again (B forgot the scratch's x), the new x's bits */
static void check_xq_forget(void) {
    const int t = 12, I = 2048, OA = 2048, OB = 16, S = 6;
    long rb = ref_row_bytes(t, I);
    int bb = ref_block_bytes(t);
    uint8_t *w = (uint8_t *)malloc((size_t)OA * rb);
    for (size_t i = 0; i < (size_t)OA * rb; i++) w[i] = (uint8_t)rnd();
    for (size_t k = 0; k + bb <= (size_t)OA * rb; k += bb) bd_fix(t, w + k);
    float *x = (float *)malloc((size_t)S * I * 4), *x2 = (float *)malloc((size_t)S * I * 4);
    float *want = (float *)malloc((size_t)S * OA * 4), *got = (float *)malloc((size_t)S * OA * 4);
    for (int i = 0; i < S * I; i++) { x[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f; x2[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f; }
    ColiCudaTensor *ta = NULL, *tb = NULL;
    float *xd, *ya, *yb;
    cudaMalloc(&xd, (size_t)S * I * 4); cudaMalloc(&ya, (size_t)S * OA * 4); cudaMalloc(&yb, (size_t)S * OB * 4);
    float *wf = (float *)malloc((size_t)OB * I * 4);
    for (int i = 0; i < OB * I; i++) wf[i] = ((int)(rnd() % 2001) - 1000) * 1e-3f;
    int ok = coli_cuda_tensor_upload(&ta, w, NULL, 100 + t, I, OA, 0) && coli_cuda_tensor_upload(&tb, wf, NULL, 0, I, OB, 0);
    free(wf);
    cudaMemcpy(xd, x2, (size_t)S * I * 4, cudaMemcpyHostToDevice);
    ok = ok && coli_cuda_tensor_gemm_async(ta, ya, xd, S, NULL) && cudaDeviceSynchronize() == cudaSuccess;
    cudaMemcpy(want, ya, (size_t)S * OA * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(xd, x, (size_t)S * I * 4, cudaMemcpyHostToDevice);
    ok = ok && coli_cuda_tensor_gemm_async(ta, ya, xd, S, NULL);
    cudaMemcpy(xd, x2, (size_t)S * I * 4, cudaMemcpyHostToDevice);
    ok = ok && coli_cuda_tensor_gemm_async(tb, yb, xd, S, NULL);
    coli_cuda_bd_x_same(1);
    ok = ok && coli_cuda_tensor_gemm_async(ta, ya, xd, S, NULL) && cudaDeviceSynchronize() == cudaSuccess;
    coli_cuda_bd_x_same(0);
    cudaMemcpy(got, ya, (size_t)S * OA * 4, cudaMemcpyDeviceToHost);
    if (!ok || memcmp(got, want, (size_t)S * OA * 4)) { printf("FAIL the chain's word after a matmul without it: a stale quantization of x\n"); fails++; }
    else printf("mmq: a matmul without the chain's word forgets the scratch's x, the next one with it quantizes again\n");
    if (ta) coli_cuda_tensor_free(ta);
    if (tb) coli_cuda_tensor_free(tb);
    cudaFree(xd); cudaFree(ya); cudaFree(yb);
    free(w); free(x); free(x2); free(want); free(got);
}

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* Exhaustive NVFP4 (fmt 140) bit-exactness verification: compares fast path (g_bd_nvfp4_fast=1:
 * bd_dec16h(40) + deferred HcgW<240> + 0-SMEM 2-pass bd_gemv_f_nvfp4_k + persistent ctx->hcgp[8])
 * against exact dev baseline (g_bd_nvfp4_fast=0) across all 256 UE4M3 scales x 16 nibbles,
 * Inkling-2-Mini shapes (2304->1152 and 1152->2304), S = 1..200, and 2 concurrent streams. */
static void check_nvfp4_bits(int do_bench) {
    const int shapes[][2] = {{2304, 1152}, {1152, 2304}};
    const int S_gemv[] = {1, 2, 3, 4, 5, 7, 8, 9, 10, 15};
    const int S_gemm[] = {16, 40, 64, 65, 128, 200};
    const int Smax = 200;
    for (int sh = 0; sh < 2; sh++) {
        const int I = shapes[sh][0], O = shapes[sh][1], rw = (I / 64) * 9;
        const size_t wbytes = (size_t)O * rw * 4;
        uint8_t *w = (uint8_t *)malloc(wbytes);
        for (size_t i = 0; i < wbytes; i++) w[i] = (uint8_t)rnd();
        /* Inject EVERY scale byte 0x00..0xFF and EVERY nibble pair 0x00..0xFF into the first 64 blocks */
        for (int blk = 0; blk < 64; blk++) {
            uint8_t *bp = w + (size_t)blk * 36;
            for (int sb = 0; sb < 4; sb++) {
                bp[sb] = (uint8_t)(blk * 4 + sb);
                for (int j = 0; j < 8; j++) bp[4 + 8 * sb + j] = (uint8_t)((j << 4) | ((j + 8) & 15));
            }
        }
        float *x = (float *)malloc((size_t)Smax * I * 4);
        for (size_t i = 0; i < (size_t)Smax * I; i++) x[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f;
        bd_u32 *wd = NULL; float *xd = NULL, *y0d = NULL, *y1d = NULL;
        cudaMalloc(&wd, wbytes); cudaMalloc(&xd, (size_t)Smax * I * 4);
        cudaMalloc(&y0d, (size_t)Smax * O * 4); cudaMalloc(&y1d, (size_t)Smax * O * 4);
        cudaMemcpy(wd, w, wbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(xd, x, (size_t)Smax * I * 4, cudaMemcpyHostToDevice);
        float *y0 = (float *)malloc((size_t)Smax * O * 4), *y1 = (float *)malloc((size_t)Smax * O * 4);

        auto cmp_bits = [&](const char *kind, int S, double t0_us, double t1_us) {
            cudaMemcpy(y0, y0d, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(y1, y1d, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
            size_t diffs = 0, first = 0; uint32_t b0 = 0, b1 = 0;
            for (size_t i = 0; i < (size_t)S * O; i++) {
                uint32_t u0, u1; memcpy(&u0, &y0[i], 4); memcpy(&u1, &y1[i], 4);
                if (u0 != u1) { if (!diffs) { first = i; b0 = u0; b1 = u1; } diffs++; }
            }
            if (diffs) {
                printf("FAIL nvfp4-%s [%d x %d] S=%d: %zu diffs (first=%zu ref=%08x cand=%08x)\n", kind, O, I, S, diffs, first, b0, b1);
                fails++;
            } else if (do_bench) {
                printf("  ok nvfp4-%-4s [%4d x %4d] S=%3d: dev=%7.1f us | fast=%7.1f us | %5.2fx | 0 diffs\n",
                       kind, O, I, S, t0_us, t1_us, t0_us / t1_us);
            }
        };
        for (int S : S_gemv) {
            cudaMemset(y0d, 0, (size_t)S * O * 4); cudaMemset(y1d, 0, (size_t)S * O * 4);
            g_bd_nvfp4_fast = 0;
            int ok0 = bd_gemv_launch(y0d, xd, wd, g_tab, 140, I, O, rw, S, g_smem, 0, 0) && cudaDeviceSynchronize() == cudaSuccess;
            double t0 = 0, t1 = 0;
            if (do_bench) {
                double a = now();
                for (int r = 0; r < 20; r++) bd_gemv_launch(y0d, xd, wd, g_tab, 140, I, O, rw, S, g_smem, 0, 0);
                cudaDeviceSynchronize(); t0 = (now() - a) * 1e6 / 20.0;
            }
            g_bd_nvfp4_fast = 1;
            int ok1 = bd_gemv_launch(y1d, xd, wd, g_tab, 140, I, O, rw, S, g_smem, 0, 0) && cudaDeviceSynchronize() == cudaSuccess;
            if (do_bench) {
                double a = now();
                for (int r = 0; r < 20; r++) bd_gemv_launch(y1d, xd, wd, g_tab, 140, I, O, rw, S, g_smem, 0, 0);
                cudaDeviceSynchronize(); t1 = (now() - a) * 1e6 / 20.0;
            }
            if (!ok0 || !ok1) { printf("FAIL nvfp4-gemv [%d x %d] S=%d: launch failed\n", O, I, S); fails++; }
            else cmp_bits("gemv", S, t0, t1);
        }
        for (int S : S_gemm) {
            cudaMemset(y0d, 0, (size_t)S * O * 4); cudaMemset(y1d, 0, (size_t)S * O * 4);
            g_bd_nvfp4_fast = 0;
            int ok0 = coli_cuda_bd_gemm_raw(0, wd, 140, I, O, rw, xd, y0d, S, NULL) && cudaDeviceSynchronize() == cudaSuccess;
            double t0 = 0, t1 = 0;
            if (do_bench) {
                double a = now();
                for (int r = 0; r < 20; r++) coli_cuda_bd_gemm_raw(0, wd, 140, I, O, rw, xd, y0d, S, NULL);
                cudaDeviceSynchronize(); t0 = (now() - a) * 1e6 / 20.0;
            }
            g_bd_nvfp4_fast = 1;
            int ok1 = coli_cuda_bd_gemm_raw(0, wd, 140, I, O, rw, xd, y1d, S, NULL) && cudaDeviceSynchronize() == cudaSuccess;
            if (do_bench) {
                double a = now();
                for (int r = 0; r < 20; r++) coli_cuda_bd_gemm_raw(0, wd, 140, I, O, rw, xd, y1d, S, NULL);
                cudaDeviceSynchronize(); t1 = (now() - a) * 1e6 / 20.0;
            }
            if (!ok0 || !ok1) { printf("FAIL nvfp4-gemm [%d x %d] S=%d: launch failed\n", O, I, S); fails++; }
            else cmp_bits("gemm", S, t0, t1);
        }
        /* Concurrent 2-stream check on persistent ctx->hcgp[8] (mirrors cu_xb g_sub[0..1]) */
        if (sh == 0) {
            cudaStream_t s0, s1; cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking); cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
            float *r0d = NULL, *r1d = NULL, *c0d = NULL, *c1d = NULL;
            const int Sa = 40, Sb = 96;
            cudaMalloc(&r0d, (size_t)Sa * O * 4); cudaMalloc(&r1d, (size_t)Sb * O * 4);
            cudaMalloc(&c0d, (size_t)Sa * O * 4); cudaMalloc(&c1d, (size_t)Sb * O * 4);
            g_bd_nvfp4_fast = 0;
            coli_cuda_bd_gemm_raw(0, wd, 140, I, O, rw, xd, r0d, Sa, NULL);
            coli_cuda_bd_gemm_raw(0, wd, 140, I, O, rw, xd + (size_t)Sa * I, r1d, Sb, NULL);
            cudaDeviceSynchronize();
            g_bd_nvfp4_fast = 1;
            for (int rep = 0; rep < 6; rep++) {
                coli_cuda_bd_gemm_raw(0, wd, 140, I, O, rw, xd, c0d, Sa, s0);
                coli_cuda_bd_gemm_raw(0, wd, 140, I, O, rw, xd + (size_t)Sa * I, c1d, Sb, s1);
            }
            cudaStreamSynchronize(s0); cudaStreamSynchronize(s1);
            cudaMemcpy(y0, r0d, (size_t)Sa * O * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(y1, c0d, (size_t)Sa * O * 4, cudaMemcpyDeviceToHost);
            int bad0 = memcmp(y0, y1, (size_t)Sa * O * 4) != 0;
            cudaMemcpy(y0, r1d, (size_t)Sb * O * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(y1, c1d, (size_t)Sb * O * 4, cudaMemcpyDeviceToHost);
            int bad1 = memcmp(y0, y1, (size_t)Sb * O * 4) != 0;
            if (bad0 || bad1) { printf("FAIL nvfp4-2stream: bad0=%d bad1=%d\n", bad0, bad1); fails++; }
            else printf("  ok nvfp4-2stream persistent hcgp[8]: 0 diffs\n");
            cudaFree(r0d); cudaFree(r1d); cudaFree(c0d); cudaFree(c1d);
            cudaStreamDestroy(s0); cudaStreamDestroy(s1);
        }
        cudaFree(wd); cudaFree(xd); cudaFree(y0d); cudaFree(y1d);
        free(w); free(x); free(y0); free(y1);
    }
    g_bd_nvfp4_fast = -1;
    printf("nvfp4-bits: %s\n", fails ? "FAILED" : "all 0 diffs");
}

extern "C" int coli_cuda_ink2_prefill_moe_async(int device, const float *x, float *y,
                                                const CcInk2PrefillMoe *p, void *stream);
__device__ __forceinline__ float test_situ_tanh(float x) { return fabsf(x) < 0.000244140625f ? x : tanhf(x); }
__global__ static void test_ref_act_k(float *g, const float *u, long long n, float a, float b) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float gt = g[i], ut = u[i];
    g[i] = a * test_situ_tanh(gt / a) * (1.f / (1.f + expf(-gt))) * (b * test_situ_tanh(ut / b));
}
/* The three prompt routers must agree on each rank, not just the histogram. A zero
 * projection gives identical logits even in the fused kernel; the bias sets the order. */
static void check_ink2_router_order(void) {
    DeviceContext *ctx = find_ctx(0);
    if (!ctx || ctx->compute_major < 8) { puts("  SKIP fused router order: requires sm_80+"); return; }
    constexpr int S = 64, E = 128, K = 8, D = 256;
    std::vector<float> zero((size_t)E * D), bias(E);
    std::vector<int> order(E), ranks(S * K);
    float *x = nullptr, *db = nullptr, *dw = nullptr;
    int *out = nullptr, *cnt = nullptr; unsigned *sem = nullptr;
    ColiCudaTensor *t = nullptr;
    bool ok = cudaMalloc(&x, S * D * sizeof(float)) == cudaSuccess && cudaMemset(x, 0, S * D * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&db, E * sizeof(float)) == cudaSuccess && cudaMalloc(&dw, S * K * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&out, S * K * sizeof(int)) == cudaSuccess && cudaMalloc(&cnt, E * sizeof(int)) == cudaSuccess &&
              cudaMalloc(&sem, (1 + E) * sizeof(unsigned)) == cudaSuccess &&
              coli_cuda_tensor_upload(&t, zero.data(), nullptr, 0, D, E, 0) && coli_cuda_ink2_f32_bf16_prep(t, zero.data());
    for (int ties = 0; ok && ties <= 1; ties++) {
        for (int e = 0; e < E; e++) { order[e] = e; bias[e] = (float)((37 * e) % (ties ? 8 : E)); }
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return bias[a] != bias[b] ? bias[a] > bias[b] : a < b;
        });
        ok = cudaMemcpy(db, bias.data(), E * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        for (int path = 0; ok && path < 3; path++) {
            int *picked = out;
            if (path == 2) {
                CcInk2PfRouteWin p = {S, E, K, 0, 1, 0, S, 0, 1.f, 0, nullptr, nullptr};
                ok = ink2_pf_reserve_droute(ctx, ink2_pf_vm_droute_layout(nullptr, S).bytes, nullptr);
                if (!ok) break;
                picked = ink2_pf_vm_droute_layout(ctx->ink2_pf_droute, S).pos;
                ok = cudaMemset(picked, 0xff, S * K * sizeof(int)) == cudaSuccess &&
                     coli_cuda_ink2_pf_router_fused_async(t, x, nullptr, nullptr, db, cnt, &p, 0, nullptr) == 1;
            } else {
                ok = cudaMemset(out, 0xff, S * K * sizeof(int)) == cudaSuccess &&
                     cudaMemset(sem, 0, (E + 1) * sizeof(unsigned)) == cudaSuccess;
                if (!ok) break;
                if (path == 0) ink2_pf_route_128_k<<<S / 4, 128>>>(x, db, out, dw, S, 1.f);
                else ink2_pf_route_place_win_k<<<S / 4, 128>>>(x, db, dw, (int *)(sem + 1), out, cnt,
                                                               sem, nullptr, 0, S, S / 4, 1.f, 0);
            }
            ok = ok && cudaMemcpy(ranks.data(), picked, ranks.size() * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
            for (int j = 0; ok && j < S * K; j++) ok = (path ? ranks[j] >> 16 : ranks[j]) == order[j % K];
            printf("  %s router rank path=%d ties=%d\n", ok ? "ok" : "FAIL", path, ties);
        }
    }
    if (!ok) fails++;
    if (t) coli_cuda_tensor_free(t);
    cudaFree(x); cudaFree(db); cudaFree(dw); cudaFree(out); cudaFree(cnt); cudaFree(sem);
}
/* A sizing query returns no pointers; a bound layout still puts every field at its byte offset. */
static void check_ink2_route_layout(void) {
    alignas(256) unsigned char storage[11008];
    const auto s = ink2_pf_droute_layout(nullptr, 64), b = ink2_pf_droute_layout(storage, 64);
    const auto m = ink2_pf_vm_droute_layout(nullptr, 64), v = ink2_pf_vm_droute_layout(storage, 64);
    auto at = [&](const void *ptr, size_t off) { return ptr == storage + off; };
    const bool ok = !s.ids && !s.weff && !s.tok && !s.exp && !s.pos && !s.cur && !s.bige &&
                    !m.cur_tmp && !m.weff && !m.pos && !m.tok && !m.ids_tmp &&
                    s.bytes == sizeof storage && b.bytes == s.bytes && m.bytes == 7168 && v.bytes == m.bytes &&
                    at(b.ids, 0) && at(b.weff, 2048) && at(b.tok, 4096) && at(b.exp, 6144) &&
                    at(b.pos, 8192) && at(b.cur, 10240) && at(b.bige, 10752) &&
                    at(v.cur_tmp, 0) && at(v.weff, 1024) && at(v.pos, 3072) && at(v.tok, 5120) && v.ids_tmp == v.tok;
    printf("  %s router scratch layouts\n", ok ? "ok" : "FAIL");
    if (!ok) fails++;
}
static void check_ink2_prefill_moe(int do_bench) {
    check_ink2_route_layout();
    check_ink2_router_order();
    /* bit-identical A/B check of coli_cuda_ink2_prefill_moe_async, the grouped prompt MoE, against dev's path
     * (g_bd_nvfp4_fast=0 per-expert bd_gemv_launch / coli_cuda_bd_gemm_raw + cu_act_k + CPU scatter-sum).
     * Tests Inkling-2-Mini real geometry [D=2304, I=1152, E=128, K=8] across S in {64, 512, 1024},
     * both NVFP4 (fmt=140, xscaled=1) and Q8_0 (fmt=108, xscaled=0), both host_fma=0/1,
     * covering n=0, n=1, n=2..15, n=16..64, n>64 (skewed hot expert) and trimmed rank (-1). */
    const int D = 2304, I = 1152, E = 128, K = 8;
    const float act_a = 15.f, act_b = 15.f;
    struct Case { int fmt, xscaled, S, host_fma; const char *name; bool device_route = false; };
    const Case cases[] = {
        {140, 1,   64, 1, "nvfp4-S64-fma1"},
        {140, 1,  512, 1, "nvfp4-S512-fma1"},
        {140, 1, 1024, 1, "nvfp4-S1024-fma1"},
        {140, 1,   64, 0, "nvfp4-S64-fma0"},
        {108, 0,   64, 1, "q8_0-S64-fma1"},
        {108, 0,  512, 1, "q8_0-S512-fma1"},
        {108, 0, 1024, 1, "q8_0-S1024-fma1"},
        {140, 1,   64, 1, "nvfp4-device-route-scales", true},
    };
    const int Smax = 1024;
    float *hX = (float *)malloc((size_t)Smax * D * 4);
    for (size_t i = 0; i < (size_t)Smax * D; i++) hX[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f;
    float *dX_in = NULL, *dY_cand = NULL;
    cudaMalloc(&dX_in, (size_t)Smax * D * 4);
    cudaMalloc(&dY_cand, (size_t)Smax * D * 4);
    cudaMemcpy(dX_in, hX, (size_t)Smax * D * 4, cudaMemcpyHostToDevice);

    /* Allocate 128 distinct experts (reused across NVFP4 cases, then reallocated for Q8_0) */
    for (int fidx = 0; fidx < 2; fidx++) {
        const int fmt = fidx == 0 ? 140 : 108;
        const size_t rb_gu = (size_t)D / BD_BLK[fmt - 100] * BD_BYTES[fmt - 100];
        const size_t rb_dn = (size_t)I / BD_BLK[fmt - 100] * BD_BYTES[fmt - 100];
        const int rw_gu = (int)((rb_gu + 3) / 4), rw_dn = (int)((rb_dn + 3) / 4);
        const size_t wg_bytes = (size_t)I * rw_gu * 4, wd_bytes = (size_t)D * rw_dn * 4;
        /* Share a small pool of 16 distinct random expert weight sets across E=128 (keeps VRAM <120 MiB) */
        const int P = 16;
        uint8_t *pool_g = NULL, *pool_u = NULL, *pool_d = NULL;
        cudaMalloc(&pool_g, (size_t)P * wg_bytes);
        cudaMalloc(&pool_u, (size_t)P * wg_bytes);
        cudaMalloc(&pool_d, (size_t)P * wd_bytes);
        uint8_t *tmp_gu = (uint8_t *)malloc(wg_bytes), *tmp_dn = (uint8_t *)malloc(wd_bytes);
        for (int p = 0; p < P; p++) {
            for (size_t k = 0; k < wg_bytes; k++) tmp_gu[k] = (uint8_t)rnd();
            if (fmt == 140) {
                /* Inject edge-case x8=0x00..0xFF and nibbles including 8 (-0.0) into row 0 */
                for (int blk = 0; blk < D / 64; blk++) {
                    uint8_t *bp = tmp_gu + (size_t)blk * 36;
                    for (int sb = 0; sb < 4; sb++) {
                        bp[sb] = (uint8_t)((p * 17 + blk * 4 + sb) & 255);
                        for (int j = 0; j < 8; j++) bp[4 + 8 * sb + j] = (uint8_t)((j << 4) | ((j + 8) & 15));
                    }
                }
            }
            cudaMemcpy(pool_g + (size_t)p * wg_bytes, tmp_gu, wg_bytes, cudaMemcpyHostToDevice);
            for (size_t k = 0; k < wg_bytes; k++) tmp_gu[k] = (uint8_t)rnd();
            cudaMemcpy(pool_u + (size_t)p * wg_bytes, tmp_gu, wg_bytes, cudaMemcpyHostToDevice);
            for (size_t k = 0; k < wd_bytes; k++) tmp_dn[k] = (uint8_t)rnd();
            cudaMemcpy(pool_d + (size_t)p * wd_bytes, tmp_dn, wd_bytes, cudaMemcpyHostToDevice);
        }
        free(tmp_gu); free(tmp_dn);
        CcExpert tabh[E];
        float xgsc[E], xdsc[E];
        for (int e = 0; e < E; e++) {
            memset(&tabh[e], 0, sizeof tabh[e]);
            tabh[e].g = pool_g + (size_t)(e % P) * wg_bytes;
            tabh[e].u = pool_u + (size_t)(e % P) * wg_bytes;
            tabh[e].d = pool_d + (size_t)(e % P) * wd_bytes;
            xgsc[e] = 0.05f + 0.002f * (float)(e % 37);
            xdsc[e] = 0.04f + 0.0015f * (float)(e % 41);
        }

        for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
            const Case &cs = cases[ci];
            if (cs.fmt != fmt) continue;
            const int S = cs.S;
            if (cs.device_route) {
                /* Last case for this format: finite nonzero block scales and codes. */
                cudaMemset(pool_g, 0x22, (size_t)P * wg_bytes);
                cudaMemset(pool_u, 0x24, (size_t)P * wg_bytes);
                cudaMemset(pool_d, 0x21, (size_t)P * wd_bytes);
            }
            std::vector<int> ib(S * K), ofs(E), cnt(E, 0), cur(E), pos_of_rk(S * K, -1);
            std::vector<float> w_eff(S * K, 0.f);
            for (int s = 0; s < S; s++) {
                int chosen[K];
                for (int kk = 0; kk < K; kk++) {
                    int e;
                    /* Force diverse bucket distribution: hot experts (>128, 65..128), medium (16..64),
                     * small (2, 4, 8, 9, 15), singleton (1), empty (0), trimmed (-1). */
                    if (cs.device_route) e = (s * K + kk) % E;
                    else if (s == S - 1 && kk == K - 1) { e = -1; } /* trimmed rank edge case */
                    else if (S == 1024 && kk == 0 && s < 400) { e = 0; }           /* exactly 400: coal_ns1_128_128_k<true> for GU and <false> for DN */
                    else if (S == 1024 && kk == 1 && (s % 7) == 0) { e = 1; }      /* ~147 rows -> coal_128_64 GU (ns=3) + coal_ns1_128 DN (ns=1) */
                    else if (S == 1024 && kk == 2 && s < 129) { e = 2; }           /* exact 129 -> coal_ns1_128 DN edge / hcm256 */
                    else if (S == 1024 && kk == 3 && s < 128) { e = 3; }           /* exact 128 -> coal_128_64 ns=2 DN / hcm128 */
                    else if (S == 1024 && kk == 4 && s < 65)  { e = 4; }           /* exact 65 -> coal_128_64 low edge */
                    else if (S == 1024 && kk == 5 && s < 64)  { e = 5; }           /* exact 64 -> coal_64_128 edge */
                    else if (S == 1024 && kk == 6 && s < 16)  { e = 6; }           /* exact 16 -> coal_64_128 low edge */
                    else if (S == 512  && kk == 0 && (s % 5) == 0) { e = 0; }      /* ~103 rows -> coal_128_64 */
                    else if (S == 512  && kk == 1 && (s % 7) == 0) { e = 1; }      /* ~74 rows -> coal_128_64 */
                    else if (S == 512  && kk == 2 && s < 33)  { e = 118; }         /* exact 33 -> coal_64_128 */
                    else if (S == 512  && kk == 2 && s >= 33 && s < 50) { e = 119; } /* exact 17 -> coal_64_128 */
                    else if (S == 512  && kk == 2 && s >= 50 && s < 65) { e = 120; } /* exactly 15: sm15's top edge */
                    else if (S == 512  && kk == 3 && s < 9)   { e = 121; }         /* exactly 9: sm15's low edge */
                    else if (S == 512  && kk == 4 && s < 8)   { e = 122; }         /* exactly 8: sm8's top edge */
                    else if (S == 512  && kk == 4 && s >= 8 && s < 13) { e = 125; } /* exactly 5: sm8's low edge */
                    else if (S == 512  && kk == 5 && s < 4)   { e = 123; }         /* exactly 4: sm4's top edge */
                    else if (S == 512  && kk == 5 && s >= 4 && s < 7) { e = 117; } /* exactly 3: sm4's low edge */
                    else if (S == 512  && kk == 6 && s < 2)   { e = 124; }         /* exact 2 -> sm2 edge */
                    else if (kk == 7 && s < 1) { e = 126; }                        /* exactly 1: the one-row kernels with two and four outputs a warp */
                    else {
                        do {
                            const int cap_e = (S == 512) ? 117 : (S == 1024 ? 126 : E - 2);
                            const int lo_e = (S == 1024) ? 7 : 0;
                            e = lo_e + (int)(rnd() % (cap_e - lo_e)); /* leave forced experts exact & 127 empty */
                            int dup = 0;
                            for (int j = 0; j < kk; j++) if (chosen[j] == e) dup = 1;
                            if (!dup) break;
                        } while (1);
                    }
                    chosen[kk] = e;
                    ib[s * K + kk] = e;
                    if (e >= 0) {
                        cnt[e]++;
                        float w = cs.device_route ? 1.f / K : 0.05f + ((float)(rnd() % 1000) * 1e-4f);
                        w_eff[s * K + kk] = cs.xscaled ? w * xdsc[e] : w;
                    }
                }
            }
            int tot = 0;
            for (int e = 0; e < E; e++) { ofs[e] = tot; cur[e] = tot; tot += cnt[e]; }
            std::vector<int> tok_of_pos(tot), exp_of_pos(tot);
            for (int j = 0; j < S * K; j++) {
                int e = ib[j];
                if (e < 0) continue;
                int pos = cur[e]++;
                tok_of_pos[pos] = j / K;
                exp_of_pos[pos] = e;
                pos_of_rk[j] = pos;
            }

            /* True dev reference: host xp scale -> per-expert dev GEMV/GEMM + act + host scatter-sum */
            float *hXp = (float *)malloc((size_t)tot * D * 4);
            for (int pos = 0; pos < tot; pos++) {
                const float *xr = hX + (size_t)tok_of_pos[pos] * D;
                float *xd = hXp + (size_t)pos * D;
                if (cs.xscaled) { const float sc = xgsc[exp_of_pos[pos]]; for (int d = 0; d < D; d++) xd[d] = xr[d] * sc; }
                else memcpy(xd, xr, (size_t)D * 4);
            }
            float *rX = NULL, *rG = NULL, *rU = NULL, *rY = NULL;
            cudaMalloc(&rX, (size_t)tot * D * 4); cudaMalloc(&rG, (size_t)tot * I * 4);
            cudaMalloc(&rU, (size_t)tot * I * 4); cudaMalloc(&rY, (size_t)tot * D * 4);
            cudaMemcpy(rX, hXp, (size_t)tot * D * 4, cudaMemcpyHostToDevice);
            g_bd_nvfp4_fast = 0;
            auto run_ref_gpu = [&]() {
                for (int e = 0; e < E; e++) {
                    int ne = cnt[e]; if (!ne) continue;
                    int o0 = ofs[e];
                    float *xe = rX + (size_t)o0 * D, *ge = rG + (size_t)o0 * I, *ue = rU + (size_t)o0 * I, *ye = rY + (size_t)o0 * D;
                    if (ne >= 16) {
                        coli_cuda_bd_gemm_raw(0, tabh[e].g, fmt, D, I, rw_gu, xe, ge, ne, NULL);
                        coli_cuda_bd_gemm_raw(0, tabh[e].u, fmt, D, I, rw_gu, xe, ue, ne, NULL);
                    } else {
                        bd_gemv_launch(ge, xe, (const bd_u32 *)tabh[e].g, g_tab, fmt, D, I, rw_gu, ne, g_smem, 0, NULL);
                        bd_gemv_launch(ue, xe, (const bd_u32 *)tabh[e].u, g_tab, fmt, D, I, rw_gu, ne, g_smem, 0, NULL);
                    }
                    long long na = (long long)ne * I;
                    test_ref_act_k<<<(unsigned)((na + 255) / 256), 256>>>(ge, ue, na, act_a, act_b);
                    if (ne >= 16) coli_cuda_bd_gemm_raw(0, tabh[e].d, fmt, I, D, rw_dn, ge, ye, ne, NULL);
                    else          bd_gemv_launch(ye, ge, (const bd_u32 *)tabh[e].d, g_tab, fmt, I, D, rw_dn, ne, g_smem, 0, NULL);
                }
            };
            run_ref_gpu();
            cudaDeviceSynchronize();
            float *hYr = (float *)malloc((size_t)tot * D * 4);
            cudaMemcpy(hYr, rY, (size_t)tot * D * 4, cudaMemcpyDeviceToHost);
            float *hRef = (float *)calloc((size_t)S * D, 4);
            for (int s = 0; s < S; s++) {
                float *os = hRef + (size_t)s * D;
                for (int kk = 0; kk < K; kk++) {
                    int pos = pos_of_rk[s * K + kk];
                    if (pos < 0) continue;
                    float wk = w_eff[s * K + kk];
                    const float *cp = hYr + (size_t)pos * D;
                    if (cs.host_fma) {
                        for (int d = 0; d < D; d++) os[d] = fmaf(wk, cp[d], os[d]);
                    } else {
                        for (int d = 0; d < D; d++) { volatile float prod = wk * cp[d]; os[d] = os[d] + prod; }
                    }
                }
            }

            /* candidate: the prompt MoE on the device, fully grouped */
            CcInk2PrefillMoe pm{};
            pm.S = S; pm.E = E; pm.K = K; pm.D = D; pm.I = I;
            pm.fmt = fmt; pm.fmt_d = fmt; pm.tot = tot;
            pm.xscaled = cs.xscaled; pm.host_fma = cs.host_fma;
            pm.act_a = act_a; pm.act_b = act_b;
            pm.tabh = tabh; pm.xgsc = cs.xscaled ? xgsc : NULL;
            pm.ofs = ofs.data(); pm.cnt = cnt.data();
            pm.tok_of_pos = tok_of_pos.data(); pm.exp_of_pos = exp_of_pos.data();
            pm.pos_of_rk = pos_of_rk.data(); pm.w_eff = w_eff.data();
            if (cs.device_route) {
                /* Eight equal logits per row, all others lower. The host oracle above uses the
                 * same eight IDs and exact 1/8 weights, not the device router's output. */
                std::vector<float> logits((size_t)S * E, -32.f);
                std::vector<int> counts(E);
                for (int j = 0; j < S * K; j++) logits[(size_t)(j / K) * E + ib[j]] = 0.f;
                float *dl = nullptr, *db = nullptr; int *dc = nullptr;
                CcInk2PfRouteDev route = {S, E, K, 0, 1.f};
                int routed = cudaMalloc(&dl, logits.size() * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&db, E * sizeof(float)) == cudaSuccess && cudaMalloc(&dc, E * sizeof(int)) == cudaSuccess &&
                    cudaMemset(db, 0, E * sizeof(float)) == cudaSuccess &&
                    cudaMemcpy(dl, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                    coli_cuda_ink2_pf_route_dev_async(0, dl, db, dc, &route, nullptr) &&
                    cudaMemcpy(counts.data(), dc, E * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && counts == cnt;
                if (!routed) { printf("FAIL device route counts\n"); fails++; }
                cudaFree(dl); cudaFree(db); cudaFree(dc);
                pm.dev_routed = pm.moe_rows = 1; pm.xdsc = xdsc;
                pm.tok_of_pos = pm.exp_of_pos = pm.pos_of_rk = nullptr; pm.w_eff = nullptr;
                /* planar=0 rejects the tile path even when its switch is on. */
            }
            g_bd_nvfp4_fast = 1;
            cudaMemset(dY_cand, 0xA5, (size_t)S * D * 4); /* poison output to verify full overwrite without memset */
            int ok = coli_cuda_ink2_prefill_moe_async(0, dX_in, dY_cand, &pm, NULL) && cudaDeviceSynchronize() == cudaSuccess;
            float *hCand = (float *)malloc((size_t)S * D * 4);
            cudaMemcpy(hCand, dY_cand, (size_t)S * D * 4, cudaMemcpyDeviceToHost);
            size_t diffs = 0, first = 0; uint32_t b0 = 0, b1 = 0;
            for (size_t i = 0; i < (size_t)S * D; i++) {
                uint32_t u0, u1; memcpy(&u0, &hRef[i], 4); memcpy(&u1, &hCand[i], 4);
                if (u0 != u1) { if (!diffs) { first = i; b0 = u0; b1 = u1; } diffs++; }
            }
            if (cs.device_route) {
                bool nonzero = false;
                for (size_t i = 0; i < (size_t)S * D; i++) {
                    if (!std::isfinite(hRef[i])) ok = 0;
                    nonzero |= hRef[i] != 0.f;
                }
                ok = ok && nonzero;
            }
            if (!ok || diffs) {
                printf("FAIL ink2-pf-moe %s: ok=%d diffs=%zu (first s=%zu d=%zu ref=%08x cand=%08x)\n",
                       cs.name, ok, diffs, first / D, first % D, b0, b1);
                fails++;
            } else if (do_bench && cs.host_fma == 1 && !cs.device_route) {
                /* time the per-expert GPU path (g_bd_nvfp4_fast=1) against the fully grouped one */
                const int reps = S >= 512 ? 5 : 15;
                g_bd_nvfp4_fast = 1;
                run_ref_gpu(); cudaDeviceSynchronize();
                double a0 = now();
                for (int r = 0; r < reps; r++) run_ref_gpu();
                cudaDeviceSynchronize();
                double t_per_expert = (now() - a0) * 1e3 / reps;
                coli_cuda_ink2_prefill_moe_async(0, dX_in, dY_cand, &pm, NULL); cudaDeviceSynchronize();
                double a1 = now();
                for (int r = 0; r < reps; r++) coli_cuda_ink2_prefill_moe_async(0, dX_in, dY_cand, &pm, NULL);
                cudaDeviceSynchronize();
                double t_grouped = (now() - a1) * 1e3 / reps;
                printf("  ok ink2-pf-moe %-16s: per-expert=%6.2f ms | grouped=%6.2f ms | %5.2fx | 0 diffs\n",
                       cs.name, t_per_expert, t_grouped, t_per_expert / t_grouped);
            } else {
                printf("  ok ink2-pf-moe %-16s: 0 diffs\n", cs.name);
            }
            free(hXp); free(hYr); free(hRef); free(hCand);
            cudaFree(rX); cudaFree(rG); cudaFree(rU); cudaFree(rY);
        }
        cudaFree(pool_g); cudaFree(pool_u); cudaFree(pool_d);
    }
    /* check ink2_persist_scr=1 on the dense hcm_gemm (Q8_0 split-K, ns=1, and the shapes that take BM128 instead of BM256
     * for the wave tail) and on f32t_gemm */
    {
        DeviceContext *ctx = find_ctx(0);
        const int prev_ps = ctx ? ctx->ink2_persist_scr : 0;
        const int test_S[3] = {64, 512, 1024};
        struct Q8Shape { const char *tag; int I, O; };
        const Q8Shape q8s[3] = {{"R_384", 2304, 384}, {"O_2304", 3072, 2304}, {"Q_3072", 2304, 3072}};
        const int maxI = 3072, maxO = 3072, Of = 64;
        const size_t max_rb = (size_t)(maxI / 32) * 34;
        const int max_rw = (int)((max_rb + 3) / 4);
        float *hXin2 = (float *)malloc((size_t)1024 * maxI * 4);
        for (size_t k = 0; k < (size_t)1024 * maxI; k++) hXin2[k] = ((int)(rnd() % 2001) - 1000) * 1e-3f;
        float *dXin2 = NULL; cudaMalloc(&dXin2, (size_t)1024 * maxI * 4);
        cudaMemcpy(dXin2, hXin2, (size_t)1024 * maxI * 4, cudaMemcpyHostToDevice);
        uint8_t *hwq = (uint8_t *)malloc((size_t)maxO * max_rw * 4);
        for (size_t k = 0; k < (size_t)maxO * max_rw * 4; k++) hwq[k] = (uint8_t)rnd();
        void *dwq = NULL; cudaMalloc(&dwq, (size_t)maxO * max_rw * 4);
        cudaMemcpy(dwq, hwq, (size_t)maxO * max_rw * 4, cudaMemcpyHostToDevice);
        float *hwf = (float *)malloc((size_t)Of * 2304 * 4);
        for (size_t k = 0; k < (size_t)Of * 2304; k++) hwf[k] = ((int)(rnd() % 2001) - 1000) * 1e-3f;
        float *dwf = NULL; cudaMalloc(&dwf, (size_t)Of * 2304 * 4);
        cudaMemcpy(dwf, hwf, (size_t)Of * 2304 * 4, cudaMemcpyHostToDevice);
        float *dy0 = NULL, *dy1 = NULL;
        cudaMalloc(&dy0, (size_t)1024 * maxO * 4); cudaMalloc(&dy1, (size_t)1024 * maxO * 4);
        float *h0 = (float *)malloc((size_t)1024 * maxO * 4), *h1 = (float *)malloc((size_t)1024 * maxO * 4);
        for (int si = 0; si < 3; si++) {
            const int S = test_S[si];
            for (int qi = 0; qi < 3; qi++) {
                const int Iq = q8s[qi].I, Oq = q8s[qi].O;
                const int rw = (int)(((size_t)(Iq / 32) * 34 + 3) / 4);
                ColiCudaTensor tq{}; tq.weights = dwq; tq.fmt = 108; tq.I = Iq; tq.O = Oq; tq.device = 0; tq.row_words = rw;
                tq.weight_bytes = (size_t)Oq * rw * 4;
                if (ctx) ctx->ink2_persist_scr = 0;
                int ok0 = hcm_gemm(ctx, &tq, dy0, dXin2, S, NULL) && cudaDeviceSynchronize() == cudaSuccess;
                if (ctx) { (void)hcg_part_buf(ctx, NULL, 32u << 20); ctx->ink2_persist_scr = 1; }
                int ok1 = hcm_gemm(ctx, &tq, dy1, dXin2, S, NULL) && cudaDeviceSynchronize() == cudaSuccess;
                cudaMemcpy(h0, dy0, (size_t)S * Oq * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(h1, dy1, (size_t)S * Oq * 4, cudaMemcpyDeviceToHost);
                if (!ok0 || !ok1 || memcmp(h0, h1, (size_t)S * Oq * 4) != 0) {
                    printf("FAIL ink2-persist-scr hcm_gemm %s S=%d (ok=%d/%d)\n", q8s[qi].tag, S, ok0, ok1); fails++;
                } else {
                    printf("  ok ink2-persist-scr hcm_gemm %-6s S=%4d: 0 diffs\n", q8s[qi].tag, S);
                }
            }
            if (S <= 512) {
                if (ctx) ctx->ink2_persist_scr = 0;
                int ok0 = f32t_gemm(ctx, dy0, dX_in, dwf, S, 2304, Of, NULL) && cudaDeviceSynchronize() == cudaSuccess;
                if (ctx) ctx->ink2_persist_scr = 1;
                int ok1 = f32t_gemm(ctx, dy1, dX_in, dwf, S, 2304, Of, NULL) && cudaDeviceSynchronize() == cudaSuccess;
                cudaMemcpy(h0, dy0, (size_t)S * Of * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(h1, dy1, (size_t)S * Of * 4, cudaMemcpyDeviceToHost);
                if (!ok0 || !ok1 || memcmp(h0, h1, (size_t)S * Of * 4) != 0) {
                    printf("FAIL ink2-persist-scr f32t_gemm S=%d (ok=%d/%d)\n", S, ok0, ok1); fails++;
                } else {
                    printf("  ok ink2-persist-scr f32t_gemm S=%d: 0 diffs\n", S);
                }
            }
        }
        if (ctx) ctx->ink2_persist_scr = prev_ps;
        free(hXin2); free(hwq); free(hwf); free(h0); free(h1);
        cudaFree(dXin2); cudaFree(dwq); cudaFree(dwf); cudaFree(dy0); cudaFree(dy1);
    }
    cudaFree(dX_in); cudaFree(dY_cand); free(hX);
    g_bd_nvfp4_fast = -1;
    printf("ink2-pf-moe: %s\n", fails ? "FAILED" : "all 0 diffs");
}

/* the decode's helpers: exhaustive device tests of bdi_ue4m3h_pair, bdi_km4_fast and bdx_quant_q8_warp */
__global__ static void test_ue4m3_pair_k(int *err_cnt) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 65536u) return;
    const bd_u32 b0 = idx & 255u, b1 = (idx >> 8) & 255u;
    const float r0 = bdi_ue4m3h(b0), r1 = bdi_ue4m3h(b1);
    const float2 p0 = bdi_ue4m3h_pair(b0 | (b1 << 8), 0u);
    const float2 p1 = bdi_ue4m3h_pair((b0 << 16) | (b1 << 24), 1u);
    if (__float_as_uint(r0) != __float_as_uint(p0.x) || __float_as_uint(r1) != __float_as_uint(p0.y) ||
        __float_as_uint(r0) != __float_as_uint(p1.x) || __float_as_uint(r1) != __float_as_uint(p1.y))
        atomicAdd(err_cnt, 1);
}
__global__ static void test_km4_fast_k(int *err_cnt) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 65536u) return;
    const bd_u32 w_lo = idx | ((idx ^ 0xA55Au) << 16);
    const bd_u32 w_hi = (idx << 16) | (idx ^ 0x5AA5u);
    if (bdi_km4(w_lo, 0) != bdi_km4_fast<0>(w_lo) || bdi_km4(w_lo, 4) != bdi_km4_fast<4>(w_lo) ||
        bdi_km4(w_hi, 0) != bdi_km4_fast<0>(w_hi) || bdi_km4(w_hi, 4) != bdi_km4_fast<4>(w_hi))
        atomicAdd(err_cnt, 1);
}
__global__ static void test_q8_warp_ref_k(const float *x, int I, int nr, uint4 *q, float *dx) {
    const int nb = I >> 5;
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= nr * nb) return;
    const int r = idx / nb, b = idx - r * nb;
    bdx_quant_q8_block(x + (size_t)r * I, I, r, b, q, dx);
}
__global__ static void test_q8_warp_cand_k(const float *x, int I, int nr, uint4 *q, float *dx) {
    const int nb = I >> 5, qr = bd_xq_row(I);
    const int wp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), ln = (int)threadIdx.x & 31;
    if (wp >= nr * nb) return;
    const int r = wp / nb, b = wp - r * nb;
    bdx_quant_q8_warp(x[(size_t)r * I + (size_t)b * 32 + ln], r, b, nb, qr, q, dx);
}

/* the one-row decode kernels, bit-identical, and a microbenchmark with cold DRAM (>= 192 MiB):
 * f32_gemv_ink2_k, bd_gemv_q8_s1_k, bd_gemv_q8_5mat_s1_k, preq APIs,
 * bdi_ue4m3h_pair (65536 pairs), bdi_km4_fast (131072 cases), bdx_quant_q8_warp,
 * moe_bd_gu_s1_cp_k + moe_bd_dn_s1_cp_k (exact-sized ex.d OOB-safe, NVFP4 & Q8_0). */
static void check_ink2_decode_s1(int do_bench) {
    DeviceContext *ctx = find_ctx(0);
    if (!ctx) { printf("FAIL ink2-dec-s1: no ctx\n"); fails++; return; }
    const int prev_df = ctx->ink2_decode_fast, prev_cp = g_ink2_moe_cp;
    (void)ink2_dec_xq_buf(ctx, 65536u, NULL);

    /* 0. exhaustive bit-identical checks of the SWAR and warp-Q8 primitives */
    {
        int *d_err = NULL, h_err = -1;
        cudaMalloc(&d_err, 4);
        cudaMemset(d_err, 0, 4);
        test_ue4m3_pair_k<<<256, 256>>>(d_err);
        cudaDeviceSynchronize(); cudaMemcpy(&h_err, d_err, 4, cudaMemcpyDeviceToHost);
        if (h_err != 0) { printf("FAIL bdi_ue4m3h_pair: %d/65536 diffs\n", h_err); fails++; }
        else printf("  ok %-28s: 65536/65536 pairs, 0 diffs\n", "bdi_ue4m3h_pair");

        cudaMemset(d_err, 0, 4);
        test_km4_fast_k<<<256, 256>>>(d_err);
        cudaDeviceSynchronize(); cudaMemcpy(&h_err, d_err, 4, cudaMemcpyDeviceToHost);
        if (h_err != 0) { printf("FAIL bdi_km4_fast: %d diffs\n", h_err); fails++; }
        else printf("  ok %-28s: 131072/131072 cases, 0 diffs\n", "bdi_km4_fast<0/4>");
        cudaFree(d_err);

        for (int nr : {1, 3}) {
            const int I = (nr == 1) ? 3072 : 2304;
            std::vector<float> hx((size_t)nr * I);
            for (size_t i = 0; i < hx.size(); i++) hx[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f;
            /* Edge cases: all-zero block, -0.0f, tiny subnormal, huge value, tie half-to-even, NaN */
            for (int k = 0; k < 32; k++) hx[k] = (k & 1) ? -0.0f : 0.0f;
            for (int k = 0; k < 32; k++) hx[32 + k] = (k == 7) ? 1e-38f : -0.0f;
            for (int k = 0; k < 32; k++) hx[64 + k] = (k == 0) ? 127.f : (float)(k - 16) * 0.5f;
            hx[96] = NAN; hx[97] = 1.5f; hx[98] = -2.5f;
            hx[128] = 1e20f; hx[129] = -1e20f;
            const size_t nb_bytes = bd_xq_q8_bytes(I, nr);
            const int qr = bd_xq_row(I);
            float *dx = NULL; void *b0 = NULL, *b1 = NULL;
            cudaMalloc(&dx, hx.size() * 4); cudaMalloc(&b0, nb_bytes); cudaMalloc(&b1, nb_bytes);
            cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
            cudaMemset(b0, 0, nb_bytes); cudaMemset(b1, 0, nb_bytes);
            const int tot_b = nr * (I >> 5);
            test_q8_warp_ref_k<<<(tot_b + 255) / 256, 256>>>(dx, I, nr, (uint4 *)b0, (float *)((uint4 *)b0 + (size_t)nr * qr));
            test_q8_warp_cand_k<<<(tot_b * 32 + 255) / 256, 256>>>(dx, I, nr, (uint4 *)b1, (float *)((uint4 *)b1 + (size_t)nr * qr));
            cudaDeviceSynchronize();
            std::vector<uint8_t> h0(nb_bytes), h1(nb_bytes);
            cudaMemcpy(h0.data(), b0, nb_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(h1.data(), b1, nb_bytes, cudaMemcpyDeviceToHost);
            /* Compare only live q blocks (bd_x4(2*b), bd_x4(2*b+1)) and dx[r*nb+b] (padding slots untouched) */
            size_t qdiffs = 0;
            for (int r = 0; r < nr; r++) {
                for (int b = 0; b < (I >> 5); b++) {
                    const size_t o0 = ((size_t)r * qr + bd_x4(2 * b)) * 16;
                    const size_t o1 = ((size_t)r * qr + bd_x4(2 * b + 1)) * 16;
                    if (memcmp(&h0[o0], &h1[o0], 16) || memcmp(&h0[o1], &h1[o1], 16)) qdiffs++;
                    const size_t od = (size_t)nr * qr * 16 + ((size_t)r * (I >> 5) + b) * 4;
                    if (memcmp(&h0[od], &h1[od], 4)) qdiffs++;
                }
            }
            if (qdiffs) { printf("FAIL bdx_quant_q8_warp nr=%d I=%d: %zu block diffs\n", nr, I, qdiffs); fails++; }
            else printf("  ok bdx_quant_q8_warp nr=%d I=%4d: 0 diffs (incl. 0/-0/sub/huge/NaN)\n", nr, I);
            cudaFree(dx); cudaFree(b0); cudaFree(b1);
        }
    }

    auto cmp_vec = [&](const float *a, const float *b, size_t n, const char *what, double t_dev, double t_c) {
        size_t diffs = 0, first = 0; uint32_t b0 = 0, b1 = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t u0, u1; memcpy(&u0, &a[i], 4); memcpy(&u1, &b[i], 4);
            if (u0 != u1) { if (!diffs) { first = i; b0 = u0; b1 = u1; } diffs++; }
        }
        if (diffs) {
            printf("FAIL %s: %zu diffs (first=%zu ref=%08x cand=%08x)\n", what, diffs, first, b0, b1);
            fails++;
        } else if (do_bench && t_dev > 0.0) {
            printf("  ok %-28s: dev=%6.1f us | ldg=%6.1f us (%.2fx) | 0 diffs\n", what, t_dev, t_c, t_dev / t_c);
        } else {
            printf("  ok %-28s: 0 diffs\n", what);
        }
    };

    /* 1. f32_gemv_ink2_k: (2304->24, 2304->32, 2304->128, 4608->64, 1024->64) at S=1 & S=4 */
    {
        const int shapes[][3] = {{2304, 24, 1}, {2304, 32, 1}, {2304, 128, 1}, {4608, 64, 1}, {4608, 64, 4}, {1024, 64, 1}};
        for (auto &sh : shapes) {
            const int I = sh[0], O = sh[1], S = sh[2];
            std::vector<float> hx((size_t)S * I), hw((size_t)O * I), h0((size_t)S * O), h1((size_t)S * O);
            for (auto &v : hx) v = ((int)(rnd() % 20001) - 10000) * 1e-4f;
            for (auto &v : hw) v = ((int)(rnd() % 20001) - 10000) * 1e-4f;
            ColiCudaTensor *t = NULL;
            coli_cuda_tensor_upload(&t, hw.data(), NULL, 0, I, O, 0);
            float *dx = NULL, *dy0 = NULL, *dy1 = NULL;
            cudaMalloc(&dx, (size_t)S * I * 4); cudaMalloc(&dy0, (size_t)S * O * 4); cudaMalloc(&dy1, (size_t)S * O * 4);
            cudaMemcpy(dx, hx.data(), (size_t)S * I * 4, cudaMemcpyHostToDevice);
            ctx->ink2_decode_fast = 0;
            int ok0 = coli_cuda_tensor_gemm_async(t, dy0, dx, S, NULL) && cudaDeviceSynchronize() == cudaSuccess;
            double t0 = 0, t1 = 0;
            if (do_bench && S == 1) {
                double a = now();
                for (int r = 0; r < 100; r++) coli_cuda_tensor_gemm_async(t, dy0, dx, S, NULL);
                cudaDeviceSynchronize(); t0 = (now() - a) * 1e6 / 100.0;
            }
            ctx->ink2_decode_fast = 1;
            int ok1 = coli_cuda_tensor_gemm_async(t, dy1, dx, S, NULL) && cudaDeviceSynchronize() == cudaSuccess;
            if (do_bench && S == 1) {
                double a = now();
                for (int r = 0; r < 100; r++) coli_cuda_tensor_gemm_async(t, dy1, dx, S, NULL);
                cudaDeviceSynchronize(); t1 = (now() - a) * 1e6 / 100.0;
            }
            cudaMemcpy(h0.data(), dy0, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h1.data(), dy1, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
            char nm[64]; snprintf(nm, sizeof nm, "f32-gemv %dx%d S=%d", I, O, S);
            if (!ok0 || !ok1) { printf("FAIL %s launch\n", nm); fails++; }
            else cmp_vec(h0.data(), h1.data(), (size_t)S * O, nm, t0, t1);
            coli_cuda_tensor_free(t); cudaFree(dx); cudaFree(dy0); cudaFree(dy1);
        }
    }

    /* 2. bd_gemv_q8_s1_k (O_proj 3072->2304, lm_head-like 2304->200058 / 4099) & 5-mat Q+K+V+R+AG (sep=0 & sep=1) */
    {
        auto make_q8 = [&](int I, int O) -> ColiCudaTensor * {
            long rb = ref_row_bytes(8, I);
            std::vector<uint8_t> w((size_t)O * rb);
            for (size_t k = 0; k < w.size(); k++) w[k] = (uint8_t)rnd();
            for (int o = 0; o < O; o++) for (long b = 0; b + 34 <= rb; b += 34) bd_fix(8, &w[(size_t)o * rb + b]);
            ColiCudaTensor *t = NULL;
            coli_cuda_tensor_upload(&t, w.data(), NULL, 108, I, O, 0);
            return t;
        };
        const int s_shapes[][2] = {{3072, 2304}, {2304, 4099}, {2304, do_bench ? 200058 : 3072}};
        for (auto &sh : s_shapes) {
            const int I = sh[0], O = sh[1];
            ColiCudaTensor *t = make_q8(I, O);
            std::vector<float> hx(I), h0(O), h1(O);
            for (auto &v : hx) v = ((int)(rnd() % 20001) - 10000) * 1e-4f;
            float *dx = NULL, *dy0 = NULL, *dy1 = NULL;
            cudaMalloc(&dx, (size_t)I * 4); cudaMalloc(&dy0, (size_t)O * 4); cudaMalloc(&dy1, (size_t)O * 4);
            cudaMemcpy(dx, hx.data(), (size_t)I * 4, cudaMemcpyHostToDevice);
            ctx->ink2_decode_fast = 0;
            coli_cuda_tensor_gemm_async(t, dy0, dx, 1, NULL); cudaDeviceSynchronize();
            cudaMemcpy(h0.data(), dy0, (size_t)O * 4, cudaMemcpyDeviceToHost);
            double td = 0, tc = 0;
            const int reps = O > 50000 ? 15 : 80;
            if (do_bench) { double a = now(); for (int r = 0; r < reps; r++) coli_cuda_tensor_gemm_async(t, dy0, dx, 1, NULL); cudaDeviceSynchronize(); td = (now() - a) * 1e6 / reps; }
            ctx->ink2_decode_fast = 1;
            coli_cuda_tensor_gemm_async(t, dy1, dx, 1, NULL); cudaDeviceSynchronize();
            cudaMemcpy(h1.data(), dy1, (size_t)O * 4, cudaMemcpyDeviceToHost);
            if (do_bench) { double a = now(); for (int r = 0; r < reps; r++) coli_cuda_tensor_gemm_async(t, dy1, dx, 1, NULL); cudaDeviceSynchronize(); tc = (now() - a) * 1e6 / reps; }
            char nm[64]; snprintf(nm, sizeof nm, "q8-s1 %dx%d", I, O);
            cmp_vec(h0.data(), h1.data(), O, nm, td, tc);
            coli_cuda_tensor_free(t); cudaFree(dx); cudaFree(dy0); cudaFree(dy1);
        }
        /* 5-mat Q+K+V+R+AG (sep=0 & sep=1, real Inkling dims: 3072, 1024, 1024, 384, 3072) */
        const int I = 2304, O5[5] = {3072, 1024, 1024, 384, 3072};
        ColiCudaTensor *t5[5];
        for (int j = 0; j < 5; j++) t5[j] = make_q8(I, O5[j]);
        float *dx[3], *yref[5], *ycnd[5];
        for (int j = 0; j < 3; j++) {
            std::vector<float> hx(I); for (auto &v : hx) v = ((int)(rnd() % 20001) - 10000) * 1e-4f;
            cudaMalloc(&dx[j], (size_t)I * 4); cudaMemcpy(dx[j], hx.data(), (size_t)I * 4, cudaMemcpyHostToDevice);
        }
        for (int j = 0; j < 5; j++) { cudaMalloc(&yref[j], (size_t)O5[j] * 4); cudaMalloc(&ycnd[j], (size_t)O5[j] * 4); }
        for (int sep : {0, 1}) {
            const float *xk = sep ? dx[1] : dx[0], *xv = sep ? dx[2] : dx[0];
            ctx->ink2_decode_fast = 0;
            auto run_ref5 = [&]() {
                coli_cuda_tensor_gemm_async(t5[0], yref[0], dx[0], 1, NULL);
                coli_cuda_tensor_gemm_async(t5[1], yref[1], xk,    1, NULL);
                coli_cuda_tensor_gemm_async(t5[2], yref[2], xv,    1, NULL);
                coli_cuda_tensor_gemm_async(t5[3], yref[3], dx[0], 1, NULL);
                coli_cuda_tensor_gemm_async(t5[4], yref[4], dx[0], 1, NULL);
            };
            run_ref5(); cudaDeviceSynchronize();
            double td = 0, tc = 0;
            if (do_bench) { double a = now(); for (int r = 0; r < 60; r++) run_ref5(); cudaDeviceSynchronize(); td = (now() - a) * 1e6 / 60.0; }
            ctx->ink2_decode_fast = 1;
            auto check5 = [&](double &tout) {
                for (int j = 0; j < 5; j++) cudaMemset(ycnd[j], 0xA5, (size_t)O5[j] * 4);
                int r = coli_cuda_ink2_qkrvag_s1_async(t5[0], t5[1], t5[2], t5[3], t5[4], dx[0], xk, xv,
                                                       ycnd[0], ycnd[1], ycnd[2], ycnd[3], ycnd[4], NULL);
                cudaDeviceSynchronize();
                if (r != 1) { printf("FAIL qkrvag5 sep=%d r=%d\n", sep, r); fails++; return; }
                for (int j = 0; j < 5; j++) {
                    std::vector<float> a(O5[j]), b(O5[j]);
                    cudaMemcpy(a.data(), yref[j], (size_t)O5[j] * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(b.data(), ycnd[j], (size_t)O5[j] * 4, cudaMemcpyDeviceToHost);
                    if (memcmp(a.data(), b.data(), (size_t)O5[j] * 4) != 0) {
                        printf("FAIL qkrvag5 sep=%d mat=%d diffs!\n", sep, j); fails++;
                    }
                }
                if (do_bench) {
                    double a = now();
                    for (int rep = 0; rep < 60; rep++)
                        coli_cuda_ink2_qkrvag_s1_async(t5[0], t5[1], t5[2], t5[3], t5[4], dx[0], xk, xv,
                                                       ycnd[0], ycnd[1], ycnd[2], ycnd[3], ycnd[4], NULL);
                    cudaDeviceSynchronize(); tout = (now() - a) * 1e6 / 60.0;
                }
            };
            check5(tc);
            if (do_bench) printf("  ok q8-5mat sep=%d               : dev=%6.1f us | ldg=%6.1f us (%.2fx) | 0 diffs\n",
                                 sep, td, tc, td / tc);
            else printf("  ok q8-5mat sep=%d               : 0 diffs\n", sep);
        }
        for (int j = 0; j < 5; j++) { coli_cuda_tensor_free(t5[j]); cudaFree(yref[j]); cudaFree(ycnd[j]); }
        for (int j = 0; j < 3; j++) cudaFree(dx[j]);
    }

    /* 3. moe_bd_s1 + moe_sum_s1_k (NVFP4 40/40 with esc_off & Q8_0 8/8 without esc_off, real Inkling D=2304, I=1152, K=8, E=16) */
    /* Use the private table's generic fallback as the oracle. Its entries
     * here are all in file order (planar == 0). Without the table flag,
     * disabling S1 selects the public half2 NVFP4 decoder, whose arithmetic
     * differs from both the generic integer kernel and S1. */
    const int prev_repacked = ctx->ink2_repacked;
    ctx->ink2_repacked = 1;
    for (int tc = 0; tc < 2; tc++) {
        const int fmt = tc == 0 ? 40 : 8, esc = tc == 0 ? 1 : 0;
        const int D = 2304, I = 1152, K = 8, E = 16;
        const long rg = ref_row_bytes(fmt, D), rd = ref_row_bytes(fmt, I);
        const int bg = ref_block_bytes(fmt), bdb = ref_block_bytes(fmt);
        const size_t gb = (size_t)rg * I, db = (size_t)rd * D;
        const size_t esc_off = ((size_t)E * sizeof(CcExpert) + 255) / 256 * 256;
        char *htab = (char *)calloc(esc_off + (size_t)E * 8, 1);
        CcExpert *tab = (CcExpert *)htab;
        float *es = (float *)(htab + esc_off);
        std::vector<ColiCudaTensor *> tt(3 * E, nullptr);
        std::vector<uint8_t> bufG(gb), bufU(gb), bufD(db);
        for (int e = 0; e < E; e++) {
            for (size_t k = 0; k < gb; k++) { bufG[k] = (uint8_t)rnd(); bufU[k] = (uint8_t)rnd(); }
            for (size_t k = 0; k < db; k++) bufD[k] = (uint8_t)rnd();
            auto fix = [&](uint8_t *p, long rlen, int blen, int rows) {
                for (int o = 0; o < rows; o++) for (long b = 0; b + blen <= rlen; b += blen) {
                    bd_fix(fmt, p + (size_t)o * rlen + b);
                    if (fmt == 40) for (int j = 0; j < 4; j++) p[(size_t)o * rlen + b + j] = (uint8_t)(((2 + rnd() % 3) << 3) | (rnd() & 7));
                }
            };
            fix(bufG.data(), rg, bg, I); fix(bufU.data(), rg, bg, I); fix(bufD.data(), rd, bdb, D);
            coli_cuda_tensor_upload(&tt[3 * e], bufG.data(), NULL, 100 + fmt, D, I, 0);
            coli_cuda_tensor_upload(&tt[3 * e + 1], bufU.data(), NULL, 100 + fmt, D, I, 0);
            coli_cuda_tensor_upload(&tt[3 * e + 2], bufD.data(), NULL, 100 + fmt, I, D, 0);
            const float *sc; int gsz;
            coli_cuda_tensor_dev(tt[3 * e], &tab[e].g, &sc, &gsz);
            coli_cuda_tensor_dev(tt[3 * e + 1], &tab[e].u, &sc, &gsz);
            coli_cuda_tensor_dev(tt[3 * e + 2], &tab[e].d, &sc, &gsz);
            es[2 * e] = esc ? 0.08f + 0.01f * (e % 7) : 1.f;
            es[2 * e + 1] = esc ? 0.06f + 0.01f * (e % 5) : 1.f;
        }
        std::vector<float> hx(D), hw(K), h0(D), h1(D), h2(D);
        std::vector<int> hids(K);
        for (auto &v : hx) v = ((int)(rnd() % 20001) - 10000) * 1e-4f;
        for (int k = 0; k < K; k++) { hids[k] = (k == 7 && tc == 1) ? -1 : k * 2 % E; hw[k] = 0.05f + 0.03f * k; }
        char *dtab = NULL; float *dx = NULL, *dw = NULL, *dy0 = NULL, *dy1 = NULL, *dh = NULL; int *di = NULL;
        cudaMalloc(&dtab, esc_off + (size_t)E * 8); cudaMalloc(&dx, (size_t)D * 4); cudaMalloc(&dw, (size_t)K * 4);
        cudaMalloc(&dy0, (size_t)D * 4); cudaMalloc(&dy1, (size_t)D * 4);
        cudaMalloc(&dh, cc_moe_hid_floats(1, K, D, I, E) * 4); cudaMalloc(&di, (size_t)K * 4);
        cudaMemcpy(dtab, htab, esc_off + (size_t)E * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), (size_t)D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), (size_t)K * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(di, hids.data(), (size_t)K * 4, cudaMemcpyHostToDevice);
        CcMoe mp{};
        mp.S = 1; mp.K = K; mp.D = D; mp.I = I; mp.fmt = 100 + fmt; mp.fmt_d = 100 + fmt; mp.parts = 3; mp.E = E;
        mp.act = 1; mp.x_row = D; mp.i_row = K; mp.w_row = K; mp.y_row = D; mp.h_off = -1;
        mp.esc_off = esc ? (int)esc_off : 0; mp.act_a = 15.f; mp.act_b = 15.f;
        ctx->ink2_decode_fast = 0;
        coli_cuda_moe_async(0, (const CcExpert *)dtab, dx, di, dw, dh, dy0, NULL, &mp, NULL); cudaDeviceSynchronize();
        cudaMemcpy(h0.data(), dy0, (size_t)D * 4, cudaMemcpyDeviceToHost);
        ctx->ink2_decode_fast = 1; g_ink2_moe_cp = 1;
        cudaMemset(dy1, 0xA5, (size_t)D * 4);
        coli_cuda_moe_async(0, (const CcExpert *)dtab, dx, di, dw, dh, dy1, NULL, &mp, NULL); cudaDeviceSynchronize();
        cudaMemcpy(h1.data(), dy1, (size_t)D * 4, cudaMemcpyDeviceToHost);
        /* Also test pre-quantized coli_cuda_ink2_moe_s1_preq_async with exact-sized ex.d */
        {
            const size_t q8b = bd_xq_q8_bytes(D, 1);
            void *dq8 = NULL;
            cudaMalloc(&dq8, q8b);
            const int nb = D >> 5, qr = bd_xq_row(D);
            test_q8_warp_cand_k<<<(nb * 32 + 255) / 256, 256>>>(dx, D, 1, (uint4 *)dq8, (float *)((uint4 *)dq8 + qr));
            cudaMemset(dy1, 0xA5, (size_t)D * 4);
            int rp = coli_cuda_ink2_moe_s1_preq_async(0, (const CcExpert *)dtab, dq8, di, dw, dh, dy1, &mp, NULL);
            cudaDeviceSynchronize();
            cudaMemcpy(h2.data(), dy1, (size_t)D * 4, cudaMemcpyDeviceToHost);
            if (rp != 1 || memcmp(h0.data(), h2.data(), (size_t)D * 4) != 0) {
                printf("FAIL moe-s1-preq %s (rp=%d diffs!)\n", fmt == 40 ? "nvfp4" : "q8_0", rp);
                fails++;
            } else {
                printf("  ok moe-s1-preq %-16s: 0 diffs (exact-sized ex.d)\n", fmt == 40 ? "nvfp4" : "q8_0");
            }
            cudaFree(dq8);
        }
        /* Also check the fallback without shared memory (g_ink2_moe_cp = 0) bit-exactness */
        g_ink2_moe_cp = 0;
        cudaMemset(dy1, 0xA5, (size_t)D * 4);
        coli_cuda_moe_async(0, (const CcExpert *)dtab, dx, di, dw, dh, dy1, NULL, &mp, NULL); cudaDeviceSynchronize();
        cudaMemcpy(h2.data(), dy1, (size_t)D * 4, cudaMemcpyDeviceToHost);
        if (memcmp(h0.data(), h2.data(), (size_t)D * 4) != 0) { printf("FAIL moe-s1-nocp %s diffs\n", fmt == 40 ? "nvfp4" : "q8_0"); fails++; }
        char nm[64]; snprintf(nm, sizeof nm, "moe-s1-cp %s (K=8)", fmt == 40 ? "nvfp4" : "q8_0");
        cmp_vec(h0.data(), h1.data(), D, nm, 0.0, 0.0);
        cudaFree(dtab); cudaFree(dx); cudaFree(dw); cudaFree(dy0); cudaFree(dy1); cudaFree(dh); cudaFree(di);
        for (auto *p : tt) if (p) coli_cuda_tensor_free(p);
        free(htab);
    }

    /* 4. a microbenchmark with cold DRAM (>= 192 MiB of distinct weights), so that the L4's 48 MiB of L2 cannot hide
     * the reads: generic is dev's moe_bd_gu/dn_k, s1 moe_bd_s1_k without shared memory, cp the cp.async.cg kernels
     * with preq (the names the output prints) */
    if (do_bench) {
        printf("--- Cold-DRAM (>=192 MiB) Decode Microbench (L4 ceiling ~258 GB/s; >265 GB/s = L2 leak!) ---\n");
        for (int tc = 0; tc < 2; tc++) {
            const int fmt = tc == 0 ? 40 : 8, esc = tc == 0 ? 1 : 0;
            const int D = 2304, I = 1152, K = 8;
            const int M = (fmt == 40) ? 6 : 3;   /* 6 * 35.83 MB = 215 MB NVFP4; 3 * 67.68 MB = 203 MB Q8_0 */
            const int E = M * K;
            const long rg = ref_row_bytes(fmt, D), rd = ref_row_bytes(fmt, I);
            const size_t gb = (size_t)rg * I, db = (size_t)rd * D;
            const size_t layer_bytes = (size_t)K * (2 * gb + db);
            const size_t tot_bytes = (size_t)M * layer_bytes;
            const size_t esc_off = ((size_t)E * sizeof(CcExpert) + 255) / 256 * 256;
            char *htab = (char *)calloc(esc_off + (size_t)E * 8, 1);
            CcExpert *tab = (CcExpert *)htab;
            float *es = (float *)(htab + esc_off);
            uint8_t *pool_g = NULL, *pool_u = NULL, *pool_d = NULL;
            cudaMalloc(&pool_g, (size_t)E * gb);
            cudaMalloc(&pool_u, (size_t)E * gb);
            cudaMalloc(&pool_d, (size_t)E * db);
            cudaMemset(pool_g, 0x22, (size_t)E * gb);
            cudaMemset(pool_u, 0x24, (size_t)E * gb);
            cudaMemset(pool_d, 0x26, (size_t)E * db);
            for (int e = 0; e < E; e++) {
                tab[e].g = pool_g + (size_t)e * gb;
                tab[e].u = pool_u + (size_t)e * gb;
                tab[e].d = pool_d + (size_t)e * db;
                es[2 * e] = 0.08f; es[2 * e + 1] = 0.06f;
            }
            char *dtab = NULL; float *dx = NULL, *dw = NULL, *dy = NULL, *dh = NULL; int *di = NULL; void *dq8 = NULL;
            cudaMalloc(&dtab, esc_off + (size_t)E * 8); cudaMalloc(&dx, (size_t)D * 4);
            cudaMalloc(&dw, (size_t)K * 4); cudaMalloc(&dy, (size_t)D * 4);
            cudaMalloc(&dh, cc_moe_hid_floats(1, K, D, I, E) * 4);
            cudaMalloc(&di, (size_t)M * K * 4);
            cudaMalloc(&dq8, bd_xq_q8_bytes(D, 1));
            std::vector<float> hx(D, 0.01f), hw(K, 0.125f);
            std::vector<int> hids((size_t)M * K);
            for (int i = 0; i < M * K; i++) hids[i] = i;
            cudaMemcpy(dtab, htab, esc_off + (size_t)E * 8, cudaMemcpyHostToDevice);
            cudaMemcpy(dx, hx.data(), (size_t)D * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dw, hw.data(), (size_t)K * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(di, hids.data(), (size_t)M * K * 4, cudaMemcpyHostToDevice);
            const int nb = D >> 5, qr = bd_xq_row(D);
            test_q8_warp_cand_k<<<(nb * 32 + 255) / 256, 256>>>(dx, D, 1, (uint4 *)dq8, (float *)((uint4 *)dq8 + qr));
            CcMoe mp{};
            mp.S = 1; mp.K = K; mp.D = D; mp.I = I; mp.fmt = 100 + fmt; mp.fmt_d = 100 + fmt; mp.parts = 3; mp.E = E;
            mp.act = 1; mp.x_row = D; mp.i_row = K; mp.w_row = K; mp.y_row = D; mp.h_off = -1;
            mp.esc_off = esc ? (int)esc_off : 0; mp.act_a = 15.f; mp.act_b = 15.f;
            auto bench_mode = [&](int mode) -> double {
                const int reps = 24;
                auto run_once = [&]() {
                    for (int m = 0; m < M; m++) {
                        mp.i_off = m * K;
                        if (mode == 0) { ctx->ink2_decode_fast = 0; coli_cuda_moe_async(0, (const CcExpert *)dtab, dx, di, dw, dh, dy, NULL, &mp, NULL); }
                        else if (mode == 1) { ctx->ink2_decode_fast = 1; g_ink2_moe_cp = 0; coli_cuda_moe_async(0, (const CcExpert *)dtab, dx, di, dw, dh, dy, NULL, &mp, NULL); }
                        else { ctx->ink2_decode_fast = 1; g_ink2_moe_cp = 1; coli_cuda_ink2_moe_s1_preq_async(0, (const CcExpert *)dtab, dq8, di, dw, dh, dy, &mp, NULL); }
                    }
                };
                run_once(); cudaDeviceSynchronize();
                double a = now();
                for (int r = 0; r < reps; r++) run_once();
                cudaDeviceSynchronize();
                return (now() - a) * 1e6 / (double)(reps * M);
            };
            const double t_gen = bench_mode(0), t_s1 = bench_mode(1), t_cp = bench_mode(2);
            const double bw_gen = (double)layer_bytes / (t_gen * 1e3);
            const double bw_s1 = (double)layer_bytes / (t_s1 * 1e3);
            const double bw_cp = (double)layer_bytes / (t_cp * 1e3);
            printf("  COLD %-5s (%.0f MiB, %.2f MB/layer): generic=%6.1f us (%5.1f GB/s) | s1=%6.1f us (%5.1f GB/s) | s1-cp=%6.1f us (%5.1f GB/s, %+.1f%%)%s\n",
                   fmt == 40 ? "NVFP4" : "Q8_0", (double)tot_bytes / (1024.0 * 1024.0), (double)layer_bytes / 1e6,
                   t_gen, bw_gen, t_s1, bw_s1, t_cp, bw_cp, (t_gen - t_cp) / t_gen * 100.0,
                   bw_cp > 265.0 ? " [L2 LEAK!]" : "");
            cudaFree(pool_g); cudaFree(pool_u); cudaFree(pool_d);
            cudaFree(dtab); cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaFree(dh); cudaFree(di); cudaFree(dq8);
            free(htab);
        }
    }

    ctx->ink2_repacked = prev_repacked;
    ctx->ink2_decode_fast = prev_df;
    g_ink2_moe_cp = prev_cp;
    printf("ink2-dec-s1: %s\n", fails ? "FAILED" : "all 0 diffs");
}
#endif

int main(void) {
    int devs[1] = {0};
    if (!coli_cuda_init(devs, 1)) { printf("SKIP: no CUDA device\n"); return 0; }
    int bench = getenv("BENCH") && *getenv("BENCH") == '1';
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    g_smem = optin > 48 * 1024 ? (size_t)optin : 48 * 1024;
    uint32_t *tab = (uint32_t *)malloc((size_t)BDT_CU_WORDS * 4);
    bd_cu_tab_fill(tab);
    cudaMalloc(&g_tab, (size_t)BDT_CU_WORDS * 4);
    cudaMemcpy(g_tab, tab, (size_t)BDT_CU_WORDS * 4, cudaMemcpyHostToDevice);
    free(tab);
    const int types[] = {8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42, 2, 3, 6, 7, 34, 35, 39, 40, 41, 1, 30};
    const int shapes[][2] = {{2048, 300}, {4096, 70}, {768, 1000}, {12288, 40}, {2816, 33}};
    /* BENCH_MOE="tg:td:S,...": a prompt chunk's routed experts of Qwen3.8's shape (10 of 512 a row,
     * 2560 x 640) through the f16 tiles, timed */
    if (getenv("BENCH_MOE")) {
        char *spec = strdup(getenv("BENCH_MOE")), *save = NULL;
        for (char *tok = strtok_r(spec, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
            int tg = 0, td = 0, S = 0;
            /* BENCH_MOE_SHAPE="K:E:D:I": another model's (Qwen4: 8:256:2048:512) */
            int K = 10, E = 512, D = 2560, I = 640;
            if (getenv("BENCH_MOE_SHAPE") && sscanf(getenv("BENCH_MOE_SHAPE"), "%d:%d:%d:%d", &K, &E, &D, &I) != 4) { K = 10; E = 512; D = 2560; I = 640; }
            if (sscanf(tok, "%d:%d:%d", &tg, &td, &S) == 3) bench_moe(tg, td, S, K, E, D, I, 10);
        }
        free(spec); cudaFree(g_tab);
        printf(fails ? "FAILED: %d\n" : "OK\n", fails);
        return fails != 0;
    }
    /* BENCH_ONLY="t:I:O,...": time those (and check them) only, e.g. LFM3's decode matrices */
    if (getenv("NVFP4_ONLY")) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        check_nvfp4_bits(getenv("NVFP4_BENCH") && *getenv("NVFP4_BENCH") == '1');
#endif
        cudaFree(g_tab);
        printf(fails ? "FAILED: %d\n" : "OK\n", fails);
        return fails != 0;
    }
    if (getenv("INK2_PF_MOE_ONLY")) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        const int bm = getenv("INK2_PF_MOE_BENCH") && *getenv("INK2_PF_MOE_BENCH") == '1';
        check_ink2_prefill_moe(bm);
#endif
        cudaFree(g_tab);
        printf(fails ? "FAILED: %d\n" : "OK\n", fails);
        return fails != 0;
    }
    if (getenv("INK2_DEC_ONLY")) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        check_ink2_decode_s1(getenv("INK2_DEC_BENCH") && *getenv("INK2_DEC_BENCH") == '1');
#endif
        cudaFree(g_tab);
        printf(fails ? "FAILED: %d\n" : "OK\n", fails);
        return fails != 0;
    }
    if (getenv("BENCH_ONLY")) {
        char *spec = strdup(getenv("BENCH_ONLY")), *save = NULL;
        printf("BENCH (rows of x: 1 to BENCH_ROWS)\n");
        for (char *tok = strtok_r(spec, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
            int t = 0, I = 0, O = 0;
            if (sscanf(tok, "%d:%d:%d", &t, &I, &O) == 3) check(t, I, O, 1);
        }
        free(spec); cudaFree(g_tab);
        printf(fails ? "FAILED: %d\n" : "OK\n", fails);
        return fails != 0;
    }
    for (size_t i = 0; i < sizeof types / sizeof *types; i++)
        for (size_t k = 0; k < sizeof shapes / sizeof *shapes; k++) check(types[i], shapes[k][0], shapes[k][1], 0);
    {   /* a routed expert's shapes (DeepSeek V4.1's gate and down), where the batched launch takes them */
        const int et[] = {16, 17, 18, 19, 22, 10, 8, 14};
        for (size_t i = 0; i < sizeof et / sizeof *et; i++) { check(et[i], 5120, 2304, 0); check(et[i], 2304, 5120, 0); }
    }
    printf("glu: %d types and shapes, gate and up of 1 to 4 rows in one pass, the bits of the two GEMVs and the SwiGLU\n", g_glu);
    /* the routed experts: the commonest pairs of the published files, one row and a verify's */
    /* {22, 6} and {12, 7}: unsloth's Dynamic V3.1 Qwen3.8 files, IQ2_S gate and up with a Q5_0 down (UD-IQ2_XS),
     * Q4_K with Q5_1 (UD-Q4_K_XL); {16, 42}, {16, 20} and {17, 42}: their IQ2_XXS and IQ2_XS layers (UD-IQ1_M,
     * UD-Q2_0, UD-IQ2_XS); {18, 20}, {18, 6} and {23, 6}: their IQ3_XXS and IQ4_XS layers (UD-Q2_K_XL, UD-IQ3_XXS,
     * UD-Q3_K_XL, UD-IQ4_XS) */
    const int pairs[][2] = {{12, 14}, {16, 18}, {17, 17}, {22, 23}, {11, 13}, {10, 12}, {19, 29}, {21, 20}, {8, 8}, {42, 42}, {22, 42}, {22, 8},
                            {22, 6}, {12, 7}, {6, 6}, {16, 42}, {17, 42}, {16, 20}, {17, 16}, {7, 7}, {18, 20}, {18, 6}, {23, 6}};
    for (size_t i = 0; i < sizeof pairs / sizeof *pairs; i++) {
        check_moe(pairs[i][0], pairs[i][1], 1, 8, 16, 2048, 512);
        check_moe(pairs[i][0], pairs[i][1], 3, 8, 16, 1024, 768);
        check_moe(pairs[i][0], pairs[i][1], 40, 8, 16, 1024, 768);
    }
    {   /* Q1_0's, the layers of a 1.25-bit DeepSeek V4.1 file, the generator's state put back after them (the checks below
         * keep their draws) */
        const auto rng0 = g_rng;
        check_moe(41, 41, 1, 8, 16, 2048, 512);
        check_moe(41, 41, 3, 8, 16, 1024, 768);
        check_moe(41, 41, 40, 8, 16, 1024, 768);
        g_rng = rng0;
    }
    for (int g : {22, 16, 29}) for (int S : {2, 4}) check_moe(g, 42, S, 10, 24, 2560, 640);   /* Qwen3.8-Flash-Next IQ2_XS's experts, a verify's rows */
    /* the i-quants of a prompt chunk on the int8 tensor cores (hcm_moe's i8 path): Qwen4-35B's pairs at its 2048 x 512,
     * the 64-row tiles (S 40) and the 128-row ones (S 300: 32 rows an expert and more) */
    {
        const int ip[][2] = {{21, 21}, {22, 21}, {16, 21}, {17, 18}, {18, 22}, {21, 16}, {22, 17}};
        for (auto &q : ip) for (int S : {40, 300}) check_moe(q[0], q[1], S, 8, 16, 2048, 512);
        /* Q4_K's minimum (the activations' sums) and IQ1_M's per-16 scales, the generator's state put back after them (the
         * checks below keep their draws) */
        const auto rng0 = g_rng;
        const int iq[][2] = {{29, 16}, {12, 12}, {29, 12}, {12, 29}};
        for (auto &q : iq) for (int S : {40, 300}) check_moe(q[0], q[1], S, 8, 16, 2048, 512);
        g_rng = rng0;
    }
    /* Inkling-2-Mini's experts in the frame: UD-Q4_K_XL's NVFP4 with their global scales, its UD-IQ2_XXS layers, Q8_0 */
    check_moe_ink2(40, 40, 1, 8, 16, 2304, 1152, 1);   /* the Mini's shapes, the NVFP4 row's kernels */
    check_moe_ink2(40, 40, 1, 8, 16, 2304, 1152, 0);
    for (int S : {1, 3, 40}) { check_moe_ink2(40, 40, S, 8, 16, 2048, 768, 1); check_moe_ink2(16, 16, S, 8, 16, 2048, 768, 0); check_moe_ink2(8, 8, S, 8, 16, 1024, 512, 1); }
    check_moe_ink2(19, 42, 40, 8, 16, 2048, 768, 0);   /* the Mini's UD-IQ2_XXS: IQ1_S gate and up, Q2_0 down (hcg's and hcm's tiles) */
    check_moe_ink2(12, 14, 300, 8, 16, 2048, 768, 1);  /* Q4_K and Q6_K at 128-row tiles (32 rows an expert and more) */
    /* GLM-5.3-Flash's in the chain's frame (act 2, the clamped SwiGLU): UD-IQ2_XXS's IQ2_XXS gate and up with IQ3_XXS down,
     * and its other layers' IQ2_S and IQ4_XS, at its 4096 x 2048 */
    for (int S : {1, 2, 8, 40}) check_moe_ink2(16, 18, S, 8, 16, 4096, 2048, 0, 2);
    check_moe_ink2(22, 23, 2, 8, 16, 4096, 2048, 0, 2);
    check_moe_ink2(23, 23, 1, 8, 16, 4096, 2048, 0, 2);
    /* DeepSeek V4 Flash UD-Q2_K_XL's two layers of MXFP4 down (bdi_moe_has: the routed experts' only), its 17-byte blocks at
     * any byte: IQ2_XS and IQ3_XXS gate and up */
    for (int S : {1, 2, 8, 40}) check_moe_ink2(17, 39, S, 6, 16, 4096, 2048, 0, 2);
    check_moe_ink2(18, 39, 3, 6, 16, 4096, 2048, 0, 2);
    /* a prompt's rows of a layer in one call, down by slices (coli_cuda_moe_cols_async): Qwen3.8's shape, 40 experts,
     * the 64-row tiles (S 100) and the 128-row ones (S 2100), against one call of every output */
    for (int g : {42, 16}) for (int S : {100, 2100}) bench_moe(g, 42, S, 10, 40, 2560, 640, 0, 1);
    /* last: the tests above keep their random draws */
    {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
        if (major >= 8) {
            /* the GEMV's 16, 32, 32 and 8 classes (1, 4, 4 and 1 warps a block), part tiles of 16 outputs */
            const int mshape[][2] = {{2048, 300}, {5120, 1000}, {17408, 40}, {1024, 8200}};
            for (int t : {8, 12, 13, 14, 20, 23, 10, 11, 16, 17, 18, 19, 21, 22}) for (auto &sh : mshape) check_mmq(t, sh[0], sh[1]);
            printf("mmq: %d types and shapes, 1 to 8 rows on the tensor cores, each the bits of the GEMV's row alone\n", g_mmq);
            check_xq_forget();
        } else printf("mmq: SKIP (compute capability %d, the tensor cores' integer steps need 8)\n", major);
    }
    if (bench) {
        printf("BENCH (rows of x: 1 2 3 4)\n");
        if (getenv("BENCH_T")) {   /* one type and shape: BENCH_T, BENCH_I, BENCH_O */
            check(atoi(getenv("BENCH_T")), getenv("BENCH_I") ? atoi(getenv("BENCH_I")) : 4096,
                  getenv("BENCH_O") ? atoi(getenv("BENCH_O")) : 8192, 1);
            cudaFree(g_tab);
            return fails != 0;
        }
        const int bt[] = {12, 14, 8, 17, 22, 16, 21, 23, 11, 10};
        const int bs[][2] = {{2048, 248320}, {2048, 8192}, {8192, 2048}, {2048, 512}};
        for (size_t i = 0; i < sizeof bt / sizeof *bt; i++)
            for (size_t k = 0; k < sizeof bs / sizeof *bs; k++) check(bt[i], bs[k][0], bs[k][1], 1);
    }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    check_nvfp4_bits(0);
    check_ink2_prefill_moe(0);
    check_ink2_decode_s1(0);
#endif
    cudaFree(g_tab);
    printf("the batched launch checked bit for bit on %d shapes\n", g_batch_ok);
    /* the Mini's shapes, a prompt chunk's (the FP4 tensor cores where the card runs them), last: the cases above keep their data */
    for (int S : {40, 300, 1100}) check_moe_ink2(40, 40, S, 8, 64, 2304, 1152, 1);
    printf(fails ? "FAILED: %d\n" : "OK\n", fails);
    return fails != 0;
}
