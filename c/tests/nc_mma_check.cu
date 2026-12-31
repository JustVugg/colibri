/* nc_mma_check.cu: nemochonk_mma.cuh's four instructions against a CPU product, on random data.
 *
 * Built twice by make nc-mma-check: with the tensor cores (the PTX instructions) and with -DNC_EMU_MMA (the
 * shuffles AMD builds); both must match the CPU. One warp an instruction: its lanes load the fragments where the
 * PTX ISA puts them (lane = 4 g + t), run it, and write C back the same way. Needs compute 8.9 (e4m3) for the
 * tensor-core build. Exit 0 when all four agree, and __dp4a with them (the header's scalar sum on a card before
 * sm_61: build it with CUDA_ARCH=sm_60, or as compute_60 PTX for a newer card's driver to run). */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../nemochonk_mma.cuh"

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)

__device__ uint32_t pk16(const __half *p, int i0, int i1) {
    return (uint32_t)__half_as_ushort(p[i0]) | (uint32_t)__half_as_ushort(p[i1]) << 16;
}
__device__ uint32_t pk8(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

/* A [16][16] f16 by rows, B [8][16] (column n's 16 k), C [16][8] f32 in and out */
__global__ void k_f16(const __half *A, const __half *B, float *C) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    uint32_t a[4] = {pk16(A, g * 16 + 2 * t, g * 16 + 2 * t + 1), pk16(A, (g + 8) * 16 + 2 * t, (g + 8) * 16 + 2 * t + 1),
                     pk16(A, g * 16 + 2 * t + 8, g * 16 + 2 * t + 9), pk16(A, (g + 8) * 16 + 2 * t + 8, (g + 8) * 16 + 2 * t + 9)};
    const uint32_t b0 = pk16(B, g * 16 + 2 * t, g * 16 + 2 * t + 1), b1 = pk16(B, g * 16 + 2 * t + 8, g * 16 + 2 * t + 9);
    float c[4] = {C[g * 8 + 2 * t], C[g * 8 + 2 * t + 1], C[(g + 8) * 8 + 2 * t], C[(g + 8) * 8 + 2 * t + 1]};
    mma16816(c, a, b0, b1);
    C[g * 8 + 2 * t] = c[0]; C[g * 8 + 2 * t + 1] = c[1]; C[(g + 8) * 8 + 2 * t] = c[2]; C[(g + 8) * 8 + 2 * t + 1] = c[3];
}
/* A [16][32] bytes by rows, B [8][32] (column n's 32 k); e4m3 into f32 sums, or s8 into int32 */
template <bool S8>
__global__ void k_b8(const uint8_t *A, const uint8_t *B, float *Cf, int *Ci) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    uint32_t a[4] = {pk8(A + g * 32 + 4 * t), pk8(A + (g + 8) * 32 + 4 * t), pk8(A + g * 32 + 4 * t + 16), pk8(A + (g + 8) * 32 + 4 * t + 16)};
    const uint32_t b0 = pk8(B + g * 32 + 4 * t), b1 = pk8(B + g * 32 + 4 * t + 16);
    const int o[4] = {g * 8 + 2 * t, g * 8 + 2 * t + 1, (g + 8) * 8 + 2 * t, (g + 8) * 8 + 2 * t + 1};
    if (S8) {
        int c[4]; for (int i = 0; i < 4; i++) c[i] = Ci[o[i]];
        mma_s8(c, a, b0, b1);
        for (int i = 0; i < 4; i++) Ci[o[i]] = c[i];
    } else {
        float c[4]; for (int i = 0; i < 4; i++) c[i] = Cf[o[i]];
        mma_e4m3(c, a, b0, b1);
        for (int i = 0; i < 4; i++) Cf[o[i]] = c[i];
    }
}
/* four 8 x 8 matrices of halves in shared memory (rows padded), lane 8i + j pointing at row j of matrix i */
__global__ void k_ldsm(const __half *M, uint32_t *R) {
    __shared__ __align__(16) __half S[4 * 8 * 16];
    const int lane = threadIdx.x;
    for (int i = lane; i < 4 * 8 * 8; i += 32) S[(i / 8) * 16 + i % 8] = M[i];
    __syncwarp();
    uint32_t r[4];
    ldsm_x4_t(r[0], r[1], r[2], r[3], S + ((lane >> 3) * 8 + (lane & 7)) * 16);
    for (int i = 0; i < 4; i++) R[lane * 4 + i] = r[i];
}

/* __dp4a as nemochonk_cuda.cu calls it: the instruction from sm_61, the header's scalar sum below (#3666) */
__global__ void k_dp4a(const int *a, const int *b, int *c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = __dp4a(a[i], b[i], c[i]);
}

static float e4m3_host(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf((float)m, -9);
    return b & 128 ? -v : v;
}
static float rnd(void) { return (float)rand() / RAND_MAX * 2.f - 1.f; }

int main(void) {
    srand(7);
    int bad = 0;
    { /* f16 */
        __half hA[256], hB[128]; float fA[256], fB[128], C[128], R[128];
        for (int i = 0; i < 256; i++) { hA[i] = __float2half(rnd()); fA[i] = __half2float(hA[i]); }
        for (int i = 0; i < 128; i++) { hB[i] = __float2half(rnd()); fB[i] = __half2float(hB[i]); C[i] = rnd(); }
        for (int r = 0; r < 16; r++) for (int n = 0; n < 8; n++) {
            double s = C[r * 8 + n]; for (int k = 0; k < 16; k++) s += (double)fA[r * 16 + k] * fB[n * 16 + k]; R[r * 8 + n] = (float)s;
        }
        __half *dA, *dB; float *dC;
        CHECK(cudaMalloc(&dA, sizeof hA)); CHECK(cudaMalloc(&dB, sizeof hB)); CHECK(cudaMalloc(&dC, sizeof C));
        CHECK(cudaMemcpy(dA, hA, sizeof hA, cudaMemcpyHostToDevice)); CHECK(cudaMemcpy(dB, hB, sizeof hB, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dC, C, sizeof C, cudaMemcpyHostToDevice));
        k_f16<<<1, 32>>>(dA, dB, dC); CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(C, dC, sizeof C, cudaMemcpyDeviceToHost));
        float e = 0; for (int i = 0; i < 128; i++) e = fmaxf(e, fabsf(C[i] - R[i]));
        printf("mma f16 m16n8k16: max |gpu - cpu| %.2e\n", e); bad += !(e < 1e-3f);
    }
    for (int s8 = 0; s8 < 2; s8++) { /* e4m3, s8 */
        uint8_t A[512], B[256]; float Cf[128], Rf[128]; int Ci[128], Ri[128];
        for (int i = 0; i < 512; i++) { do A[i] = rand() & 255; while (!s8 && (A[i] & 127) == 127); }
        for (int i = 0; i < 256; i++) { do B[i] = rand() & 255; while (!s8 && (B[i] & 127) == 127); }
        for (int i = 0; i < 128; i++) { Cf[i] = rnd(); Ci[i] = rand() % 1000 - 500; }
        for (int r = 0; r < 16; r++) for (int n = 0; n < 8; n++) {
            double s = Cf[r * 8 + n]; long long si = Ci[r * 8 + n];
            for (int k = 0; k < 32; k++) {
                s += (double)e4m3_host(A[r * 32 + k]) * e4m3_host(B[n * 32 + k]);
                si += (long long)(int8_t)A[r * 32 + k] * (int8_t)B[n * 32 + k];
            }
            Rf[r * 8 + n] = (float)s; Ri[r * 8 + n] = (int)si;
        }
        uint8_t *dA, *dB; float *dCf; int *dCi;
        CHECK(cudaMalloc(&dA, sizeof A)); CHECK(cudaMalloc(&dB, sizeof B)); CHECK(cudaMalloc(&dCf, sizeof Cf)); CHECK(cudaMalloc(&dCi, sizeof Ci));
        CHECK(cudaMemcpy(dA, A, sizeof A, cudaMemcpyHostToDevice)); CHECK(cudaMemcpy(dB, B, sizeof B, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dCf, Cf, sizeof Cf, cudaMemcpyHostToDevice)); CHECK(cudaMemcpy(dCi, Ci, sizeof Ci, cudaMemcpyHostToDevice));
        if (s8) k_b8<true><<<1, 32>>>(dA, dB, dCf, dCi); else k_b8<false><<<1, 32>>>(dA, dB, dCf, dCi);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(Cf, dCf, sizeof Cf, cudaMemcpyDeviceToHost)); CHECK(cudaMemcpy(Ci, dCi, sizeof Ci, cudaMemcpyDeviceToHost));
        if (s8) {
            int wrong = 0; for (int i = 0; i < 128; i++) wrong += Ci[i] != Ri[i];
            printf("mma s8 m16n8k32: %d of 128 sums wrong\n", wrong); bad += wrong != 0;
        } else {
            float e = 0, m = 0; for (int i = 0; i < 128; i++) { e = fmaxf(e, fabsf(Cf[i] - Rf[i])); m = fmaxf(m, fabsf(Rf[i])); }
            printf("mma e4m3 m16n8k32: max |gpu - cpu| %.2e of %.2e\n", e, m); bad += !(e <= 1e-5f * m);
        }
    }
    { /* ldmatrix x4 trans */
        __half M[256]; uint32_t R[128];
        for (int i = 0; i < 256; i++) M[i] = __float2half((float)i);
        __half *dM; uint32_t *dR;
        CHECK(cudaMalloc(&dM, sizeof M)); CHECK(cudaMalloc(&dR, sizeof R));
        CHECK(cudaMemcpy(dM, M, sizeof M, cudaMemcpyHostToDevice));
        k_ldsm<<<1, 32>>>(dM, dR); CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(R, dR, sizeof R, cudaMemcpyDeviceToHost));
        int wrong = 0;
        for (int lane = 0; lane < 32; lane++) for (int i = 0; i < 4; i++) {
            const int g = lane >> 2, t = lane & 3;   /* column g of rows 2t and 2t + 1 */
            const float lo = (float)(i * 64 + 2 * t * 8 + g), hi = (float)(i * 64 + (2 * t + 1) * 8 + g);
            __half_raw a, b; a.x = R[lane * 4 + i] & 0xffff; b.x = R[lane * 4 + i] >> 16;
            wrong += __half2float(__half(a)) != lo || __half2float(__half(b)) != hi;
        }
        printf("ldmatrix x4 trans: %d of 128 registers wrong\n", wrong); bad += wrong != 0;
    }
    { /* dp4a: four signed byte products summed onto c, the extremes included */
        enum { N = 4096 };
        static int A[N], B[N], Cs[N], R[N];
        for (int i = 0; i < N; i++) { A[i] = (int)((unsigned)rand() ^ (unsigned)rand() << 16); B[i] = (int)((unsigned)rand() ^ (unsigned)rand() << 16); Cs[i] = rand() - RAND_MAX / 2; }
        A[0] = B[0] = (int)0x80808080u; A[1] = 0x7f7f7f7f; B[1] = (int)0x80808080u; Cs[1] = -0x7fff0000;
        int *dA, *dB, *dC;
        CHECK(cudaMalloc(&dA, sizeof A)); CHECK(cudaMalloc(&dB, sizeof B)); CHECK(cudaMalloc(&dC, sizeof Cs));
        CHECK(cudaMemcpy(dA, A, sizeof A, cudaMemcpyHostToDevice)); CHECK(cudaMemcpy(dB, B, sizeof B, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dC, Cs, sizeof Cs, cudaMemcpyHostToDevice));
        k_dp4a<<<N / 256, 256>>>(dA, dB, dC, N); CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(R, dC, sizeof R, cudaMemcpyDeviceToHost));
        int wrong = 0;
        for (int i = 0; i < N; i++) {
            int r = Cs[i];
            for (int j = 0; j < 32; j += 8) r += (int)(int8_t)(A[i] >> j) * (int)(int8_t)(B[i] >> j);
            wrong += r != R[i];
        }
        printf("dp4a: %d of %d sums wrong\n", wrong, N); bad += wrong != 0;
    }
#ifdef NC_EMU_MMA
    printf("the shuffles (NC_EMU_MMA): %s\n", bad ? "WRONG" : "ok");
#else
    printf("the tensor cores: %s\n", bad ? "WRONG" : "ok");
#endif
    return bad ? 1 : 0;
}
