/* Inkling-2 Mini's shared arithmetic, on SM89. The three FP8 matrices have
 * one scale each. Store their rounded half values in 8-column panels in
 * the order in which the m16n8k16 instructions consume them. */
__device__ __forceinline__ __half2 ccg_e4m3x2_h2(unsigned p);
namespace ink2gate {
constexpr int D = 2304, R = 64, KP = 768, SPLITS = (2 * D) / KP;
constexpr int PANEL = D * R / 4;
__device__ __forceinline__ unsigned pair(unsigned short in, float sc) {
    const float2 x = __half22float2(ccg_e4m3x2_h2(in));
    __half2 w = __floats2half2_rn(x.x * sc, x.y * sc);
    return *reinterpret_cast<unsigned *>(&w);
}
__global__ static void prep_k(uint2 *dst, const unsigned short *w, const float *scale, int I, int O) {
    COLI_PDL_WAIT();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= I * O / 4) return;
    const int row = idx / (I / 4), rem = idx % (I / 4), step = rem / 4, u = rem % 4;
    const int src = row * (I / 2) + step * 8 + u;
    dst[(step * O + row) * 4 + u] = make_uint2(pair(w[src], scale[0]), pair(w[src+4], scale[0]));
}
/* The sums follow cc_norm_k's tree, including 9 values per lane. The
 * unweighted normalized rows go directly into the down GEMM's half input. */
__global__ static void norm_k(const float *h, const float *m, __half *out, float eps) {
    COLI_PDL_WAIT();
    __shared__ float part[256];
    const int r = blockIdx.x, t = threadIdx.x;
    const int off = r * D;
    const float *a = (blockIdx.y ? m : h) + off;
    float ss = 0.f, v[9];
#pragma unroll
    for (int k = 0; k < 9; k++) { v[k] = a[t + k*256]; ss += v[k] * v[k]; }
    part[t] = ss;
    __syncthreads();
#pragma unroll
    for (int skip = 128; skip >= 32; skip >>= 1) {
        if (t < skip) part[t] += part[t + skip];
        __syncthreads();
    }
    if (t < 32) {
        float s = part[t];
#pragma unroll
        for (int skip = 16; skip >= 1; skip >>= 1) s += __shfl_down_sync(0xffffffffu, s, skip);
        if (!t) part[0] = 1.f / sqrtf(__fdiv_rn(s, (float)D) + eps);
    }
    __syncthreads();
    const float inv = part[0];
    __half *b = out + (r * 2 + blockIdx.y) * D;
#pragma unroll
    for (int k = 0; k < 9; k++) b[t + k*256] = __float2half_rn(v[k] * inv);
}
__device__ __forceinline__ void mma(float (&c)[4], uint4 a, uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
#else
    (void)c; (void)a; (void)b;
#endif
}
template<int I>
__device__ __forceinline__ uint4 loadA(const unsigned *x, int r0, int k, int S) {
    const int r = r0 + ((threadIdx.x & 31) >> 2);
    const int idx = (k / 2) + (threadIdx.x & 3);
    const unsigned *a = x + (r < S ? r : 0) * (I / 2) + idx;
    const unsigned *b = x + (r + 8 < S ? r + 8 : 0) * (I / 2) + idx;
    return make_uint4(a[0], b[0], a[4], b[4]);
}
/* Short prompts need more than six blocks. Partition the 64 output
 * columns as well. A warp keeps the same ordered 48 MMA instructions
 * for each result, independently of the block geometry. */
template<int WARPS, int PANELS>
__global__ static void __launch_bounds__(32 * WARPS) down_k(const unsigned *x, const uint2 *w, float *parts, int S) {
    COLI_PDL_WAIT();
    const int r0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * 16;
    if (r0 >= S) return;
    const int z = blockIdx.y, lane = threadIdx.x & 31;
    const int panel = blockIdx.z * PANELS;
    float acc[PANELS][4] = {};
#pragma unroll 3
    for (int t = 0; t < KP/16; t++) {
        const int k = z * KP + 16 * t;
        const uint4 a = loadA<2*D>(x, r0, k, S);
#pragma unroll
        for (int j = 0; j < PANELS; j++) mma(acc[j], a, w[(k / 16) * R * 4 + (panel + j) * 32 + lane]);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int r = r0 + (lane>>2) + i * 8;
        if (r < S) {
            float2 *p = reinterpret_cast<float2 *>(parts + (z * S + r) * R);
#pragma unroll
            for (int j = 0; j < PANELS; j++) p[4 * (panel + j) + (lane & 3)] = make_float2(acc[j][2*i], acc[j][2*i+1]);
        }
    }
}
__global__ static void sum_k(const float2 *part, __half2 *z, int count) {
    COLI_PDL_WAIT();
    int t = blockIdx.x * 256 + threadIdx.x;
    if (t >= count) return;
    float2 p = part[t];
#pragma unroll
    for (int i = 1; i < SPLITS; i++) {
        float2 v = part[i * count + t];
        p.x += v.x; p.y += v.y;
    }
    z[t] = __floats2half2_rn(p.x, p.y);
}
__global__ static void __launch_bounds__(128) apply_k(const unsigned *z, const uint2 *w, const float2 *h,
                                                     const float2 *m, float2 *y, int S) {
    COLI_PDL_WAIT();
    const int r0 = (blockIdx.y * 4 + (threadIdx.x >> 5)) * 16;
    if (r0 >= S) return;
    const int col0 = blockIdx.x * 32;
    const int lane = threadIdx.x & 31;
    float f[4][4] = {}, g[4][4] = {};
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint4 a = loadA<R>(z, r0, k * 16, S);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int pos = (k * D + col0) * 4 + j * 32 + lane;
            mma(f[j], a, w[pos]);
            mma(g[j], a, w[pos + PANEL]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int r = r0 + (lane >> 2) + i * 8;
        if (r >= S) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int off = r*(D/2) + col0/2 + j*4 + (lane&3);
            float2 hv = h[off], mv = m[off];
            y[off] = make_float2((1.f - tanhf(f[j][2*i])) * hv.x + tanhf(g[j][2*i]) * mv.x,
                                 (1.f - tanhf(f[j][2*i+1])) * hv.y + tanhf(g[j][2*i+1]) * mv.y);
        }
    }
}
}
/* The public controller's FP8 matrices all use one scale. Its usual
 * half-input GEMM has six consecutive 768-element K pieces on L4
 * (4608 into rank 64, 9 to 2048 rows). Decline other split policies. */
static int cc_ink2_gate_pack_(ColiCudaTensor *const *matrices, int count, CcBuf *packed) {
    using namespace ink2gate;
    CcCtx *c = live();
    const char *tile = getenv("COLI_CUDA_HCM_TILE"), *split = getenv("COLI_CUDA_HCM_SPLIT");
    const char *f8 = getenv("COLI_CUDA_F8_TILES");
    if (!c || !c->ink2_shared_scratch || !matrices || count < 1 || count > 128 || !packed ||
        (tile && atoi(tile)) || (split && atoi(split)) || !f8 || *f8 != '1' ||
        packed->bytes < (size_t)count * 4 * PANEL * sizeof(uint2)) return -1;
    const void *w[128 * 3];
    const float *sc[128 * 3];
    for (int k = 0; k < count * 3; k++) {
        int f, I, O;
        if (!matrices[k] || !coli_cuda_tensor_shape(matrices[k], &f, &I, &O) ||
            f != 8 || I != (k % 3 ? R : 2 * D) || O != (k % 3 ? D : R) ||
            coli_cuda_tensor_device(matrices[k]) != c->device ||
            !coli_cuda_tensor_dev(matrices[k], &w[k], &sc[k], nullptr) || !w[k] || !sc[k]) return -1;
    }
    uint2 *dst = reinterpret_cast<uint2 *>(fpw(packed));
    for (int k = 0; k < count * 3; k++) {
        const int I = k % 3 ? R : 2 * D, O = k % 3 ? D : R;
        coli_launch(prep_k, I * O / 1024, 256, 0, c->stream, dst, (const unsigned short *)w[k], sc[k], I, O);
        dst += I * O / 4;
    }
    return launched(c, "ink2 gate pack");
}
static int cc_ink2_gate_pf_(CcBuf *packed, int index, CcBuf *h, CcBuf *msg, CcBuf *y, CcBuf *xh,
                            CcBuf *part, CcBuf *z, int rows, float eps) {
    using namespace ink2gate;
    CcCtx *c = live();
    if (!c || !c->ink2_shared_scratch || !packed || !h || !msg || !y || !xh || !part || !z ||
        index < 0 || index >= 128 || rows <= CC_MOE_FRAME_ROWS || rows > 2048 ||
        packed->bytes < (size_t)(index + 1) * 4 * PANEL * sizeof(uint2) ||
        h->bytes < (size_t)rows * D * 4 || msg->bytes < (size_t)rows * D * 4 ||
        y->bytes < (size_t)rows * D * 4 || xh->bytes < (size_t)rows * D * 4 ||
        part->bytes < (size_t)SPLITS * rows * R * 4 || z->bytes < (size_t)rows * R * 2) return -1;
    const uint2 *w = reinterpret_cast<const uint2 *>(fp(packed)) + index * 4 * PANEL;
    const int pairs = rows * R / 2;
    g_st.matmuls += 3;
    coli_launch(norm_k, dim3(rows, 2), 256, 0, c->stream, fp(h), fp(msg), (__half *)fpw(xh), eps);
    if (rows <= 192)
        coli_launch((down_k<1, 2>), dim3((rows + 15) / 16, SPLITS, 4), 32, 0, c->stream,
                    (const unsigned *)fp(xh), w, fpw(part), rows);
    else
        coli_launch((down_k<4, 8>), dim3((rows + 63) / 64, SPLITS), 128, 0, c->stream,
                    (const unsigned *)fp(xh), w, fpw(part), rows);
    coli_launch(sum_k, (pairs + 255) / 256, 256, 0, c->stream, (const float2 *)fp(part), (__half2 *)fpw(z), pairs);
    coli_launch(apply_k, dim3(D / 32, (rows + 63) / 64), 128, 0, c->stream,
                (const unsigned *)fp(z), w + 2 * PANEL, (const float2 *)fp(h), (const float2 *)fp(msg), (float2 *)fpw(y), rows);
    return launched(c, "ink2 prompt gate");
}
