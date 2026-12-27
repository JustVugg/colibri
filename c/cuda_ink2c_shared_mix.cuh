/* Shared L4 prompt variant of ccg_ink2_mix4_row. Fit all five states
 * in registers but retain dev's float4 reduction and normalization. */
namespace ink2mix {
struct Out {
    float *y[4];
    int nw[3];
};
__device__ static __forceinline__ float reduce(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
/* Cache the short residual stack through the softmax. Each lane keeps
 * float4 elements t, t+256 and, in the first two warps, t+512. */
template <int NQ, bool NORM, int CAP>
__global__ static void __launch_bounds__(256)
    mix_k(const float4 *x, const float4 *blk, const float4 *w, Out out, CcInk2Mix p, int qs, float eps) {
    COLI_PDL_WAIT();
    constexpr int D4 = 576;
    int t = threadIdx.x, s = blockIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float red[CAP][NQ + 1][8], prob[NQ][CAP], rr[CAP], sum[NQ][8];
    float4 v[CAP][3], a[NQ][3];
    for (int q = 0; q < NQ; q++) {
        const float4 *qp = w + ((p.w_off + q * qs) >> 2);
#pragma unroll
        for (int j = 0; j < 3; j++)
            if (j < 2 || t < 64) a[q][j] = qp[t + j * 256];
    }
#pragma unroll
    for (int e = 0; e < CAP; e++)
        if (e <= p.nb) {
            const float4 *src = e < p.nb ? blk + (s * p.b_row >> 2) + e * D4 : x + s * D4;
#pragma unroll
            for (int j = 0; j < 3; j++)
                if (j < 2 || t < 64) v[e][j] = src[t + j * 256];
        }
#pragma unroll
    for (int e = 0; e < CAP; e++)
        if (e <= p.nb) {
            float ss = 0.f, dt[NQ] = {};
#pragma unroll
            for (int j = 0; j < 3; j++)
                if (j < 2 || t < 64) {
                    float4 b = v[e][j];
                    ss += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
                    for (int q = 0; q < NQ; q++) {
                        float4 c = a[q][j];
                        dt[q] += b.x * c.x + b.y * c.y + b.z * c.z + b.w * c.w;
                    }
                }
            ss = reduce(ss);
            if (!lane) red[e][0][warp] = ss;
#pragma unroll
            for (int q = 0; q < NQ; q++) {
                float d = reduce(dt[q]);
                if (!lane) red[e][q + 1][warp] = d;
            }
        }
    __syncthreads();
    if (!warp) {
        float sc[NQ] = {};
        if (lane <= p.nb) {
            float d = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) d += red[lane][0][k];
            float r = 1.f / sqrtf(__fdiv_rn(d, 2304.f) + p.eps);
            rr[lane] = r;
#pragma unroll
            for (int q = 0; q < NQ; q++) {
                float dot = 0.f;
#pragma unroll
                for (int k = 0; k < 8; k++) dot += red[lane][1 + q][k];
                sc[q] = (dot * r) * p.scale;
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; q++) {
            float m = __shfl_sync(0xffffffffu, sc[q], 0);
#pragma unroll
            for (int k = 1; k < CAP; k++)
                if (k <= p.nb) {
                    float b = __shfl_sync(0xffffffffu, sc[q], k);
                    if (b > m) m = b;
                }
            float p0 = lane <= p.nb ? expf(sc[q] - m) : 0.f;
            float tot = 0.f;
#pragma unroll
            for (int k = 0; k < CAP; k++)
                if (k <= p.nb) tot += __shfl_sync(0xffffffffu, p0, k);
            if (lane <= p.nb) prob[q][lane] = p0 / tot;
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < NQ; q++) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 3; j++)
            if (j < 2 || t < 64) {
                float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int e = 0; e < CAP; e++)
                    if (e <= p.nb) {
                        float4 x0 = v[e][j];
                        float r = rr[e], u = prob[q][e];
                        b.x += u * (x0.x * r);
                        b.y += u * (x0.y * r);
                        b.z += u * (x0.z * r);
                        b.w += u * (x0.w * r);
                    }
                a[q][j] = b;
                if constexpr (NORM) ss += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
            }
        if constexpr (NORM) {
            ss = reduce(ss);
            if (!lane) sum[q][warp] = ss;
        }
    }
    if constexpr (NORM) __syncthreads();
#pragma unroll
    for (int q = 0; q < NQ; q++) {
        float r = 0.f;
        if constexpr (NORM) {
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) ss += sum[q][k];
            r = rsqrtf(__fdiv_rn(ss, 2304.f) + eps);
        }
#pragma unroll
        for (int j = 0; j < 3; j++)
            if (j < 2 || t < 64) {
                float4 b = a[q][j];
                if constexpr (NORM) {
                    float4 c = w[(out.nw[q] >> 2) + t + j * 256];
                    b = make_float4(b.x * r * c.x, b.y * r * c.y, b.z * r * c.z, b.w * r * c.w);
                }
                reinterpret_cast<float4 *>(out.y[q])[s * D4 + t + j * 256] = b;
            }
    }
}
} // namespace ink2mix

static int cc_ink2_mix_shared(CcCtx *c, CcBuf *x, CcBuf *b, CcBuf *prm, const CcMixY &ys, const CcInk2Mix *p, int nq) {
    using namespace ink2mix;
    if (p->S <= CC_MOE_FRAME_ROWS || p->D != 2304 || p->nb > 4 || p->x_off || p->b_off || p->y_off || p->x_row != 2304 ||
        p->y_row != 2304 || ys.cat || (ys.nw && nq > 3))
        return 0;
    Out out = {};
    for (int k = 0; k < nq; k++) {
        out.y[k] = ys.y[k];
        if (ys.nw) out.nw[k] = ys.nw_off[k];
    }
    const float4 *blocks = p->nb ? (const float4 *)fp(b) : nullptr;
#define INK2_MIX_GO(Q, NW, N)                                                                                                         \
    coli_launch((mix_k<Q, NW, N>), p->S, 256, 0, c->stream, (const float4 *)fp(x), blocks, (const float4 *)fp(prm), out, *p, ys.qs,   \
                ys.nw_eps)
    if (nq == 4) {
        if (p->nb < 2) INK2_MIX_GO(4, false, 2);
        else INK2_MIX_GO(4, false, 5);
    } else if (nq == 3 && ys.nw) INK2_MIX_GO(3, true, 5);
    else if (nq == 3) INK2_MIX_GO(3, false, 5);
    else if (nq == 1 && ys.nw) INK2_MIX_GO(1, true, 5);
    else if (nq == 1) INK2_MIX_GO(1, false, 5);
    else return 0;
#undef INK2_MIX_GO
    return 1;
}
