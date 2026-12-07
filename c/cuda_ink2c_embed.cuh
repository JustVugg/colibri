/* cuda_ink2c_embed.cuh -- the first step of Inkling-2's forward, included by cuda_inkc.cuh after the common
 * helpers: the embedding of Q8_0 rows with the first RMSNorm. */

/* ---- the embedding: Q8_0 rows and the first norm ------------------------------------------------- */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* the Q8_0 embedding and its RMSNorm with eight warps, bit-identical: no s_x[2304] in shared memory, no wait on
 * thread 0 */
__global__ static void __launch_bounds__(256)
ccg_ink2_embd_q8_fast_k(const uint8_t *__restrict__ emb_q8, const int *__restrict__ ids,
                        const float *__restrict__ w_norm, float *__restrict__ y, float eps) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int tok = ids[s];
    __shared__ __align__(16) uint8_t s_raw[2448];
    __shared__ double s_wsum[8];
    __shared__ float s_r;
    const uint4 *src4 = reinterpret_cast<const uint4 *>(emb_q8 + (size_t)tok * 2448u);
    uint4 *dst4 = reinterpret_cast<uint4 *>(s_raw);
    if (tid < 153) dst4[tid] = src4[tid];
    __syncthreads();
    float xv[9];
    double wsum = 0.0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int b = wp * 9 + j, off = b * 34, i = b * 32 + ln;
        const uint16_t hb = (uint16_t)s_raw[off] | ((uint16_t)s_raw[off + 1] << 8);
        const float d = ccg_f16_exact(hb);
        const int8_t qs = (int8_t)s_raw[off + 2 + ln];
        const float v = __fmul_rn((float)qs, d);
        xv[j] = v;
        if (w_norm) {
            const double dv = (double)v;
            wsum = __dadd_rn(wsum, __dmul_rn(dv, dv));
        } else {
            y[(size_t)s * 2304 + i] = v;
        }
    }
    if (!w_norm) return;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum = __dadd_rn(wsum, ccg_shfl_xor_f64(wsum, off));
    if (ln == 0) s_wsum[wp] = wsum;
    __syncthreads();
    if (tid == 0) {
        const double s01 = __dadd_rn(s_wsum[0], s_wsum[1]), s23 = __dadd_rn(s_wsum[2], s_wsum[3]);
        const double s45 = __dadd_rn(s_wsum[4], s_wsum[5]), s67 = __dadd_rn(s_wsum[6], s_wsum[7]);
        const double ms_fast = __dadd_rn(__dadd_rn(s01, s23), __dadd_rn(s45, s67));
        float mean_f = 0.0f;
        if (ms_fast != 0.0) {
            const unsigned long long bits = (unsigned long long)__double_as_longlong(ms_fast);
            bool cert = false;
            if (bits > 8192ULL && bits < 0x7fefffffffffffffULL - 8192ULL) {
                const float m_lo = __double2float_rn(__ddiv_rn(__longlong_as_double((long long)(bits - 8192ULL)), 2304.0));
                const float m_hi = __double2float_rn(__ddiv_rn(__longlong_as_double((long long)(bits + 8192ULL)), 2304.0));
                if (m_lo == m_hi) { mean_f = m_lo; cert = true; }
            }
            if (!cert) {
                double ms = 0.0;
                for (int b = 0; b < 72; b++) {
                    const int off = b * 34;
                    const float d = ccg_f16_exact((uint16_t)s_raw[off] | ((uint16_t)s_raw[off + 1] << 8));
                    for (int k = 0; k < 32; k++) {
                        const double dv = (double)__fmul_rn((float)(int8_t)s_raw[off + 2 + k], d);
                        ms = __dadd_rn(ms, __dmul_rn(dv, dv));
                    }
                }
                mean_f = __double2float_rn(__ddiv_rn(ms, 2304.0));
            }
        }
        s_r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_f, eps)));
    }
    __syncthreads();
    const float r = s_r;
    float *yr = y + (size_t)s * 2304;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int i = (wp * 9 + j) * 32 + ln;
        yr[i] = __fmul_rn(__fmul_rn(xv[j], r), w_norm[i]);
    }
}

__global__ static void __launch_bounds__(256)
ccg_ink2_embd_q8_k(const uint8_t *__restrict__ emb_q8, const int *__restrict__ ids,
                   const float *__restrict__ w_norm, float *__restrict__ y, float eps) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int tok = ids[s];
    __shared__ __align__(16) uint8_t s_raw[2448];
    __shared__ float s_x[2304];
    __shared__ float s_r;
    const uint4 *src4 = reinterpret_cast<const uint4 *>(emb_q8 + (size_t)tok * 2448u);
    uint4 *dst4 = reinterpret_cast<uint4 *>(s_raw);
    if (tid < 153) dst4[tid] = src4[tid];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int i = tid + j * 256, blk = i >> 5, off = blk * 34;
        const uint16_t hb = (uint16_t)s_raw[off] | ((uint16_t)s_raw[off + 1] << 8);
        const float d = ccg_f16_exact(hb);
        const int8_t qs = (int8_t)s_raw[off + 2 + (i & 31)];
        const float xv = __fmul_rn((float)qs, d);
        if (w_norm) s_x[i] = xv;
        else y[(size_t)s * 2304 + i] = xv;
    }
    if (w_norm) {
        __syncthreads();
        if (tid == 0) {
            double ms = 0.0;
            for (int i = 0; i < 2304; i++) {
                const double v = (double)s_x[i];
                ms = __dadd_rn(ms, __dmul_rn(v, v));
            }
            s_r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__double2float_rn(__ddiv_rn(ms, 2304.0)), eps)));
        }
        __syncthreads();
        const float r = s_r;
        float *yr = y + (size_t)s * 2304;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            const int i = tid + j * 256;
            yr[i] = __fmul_rn(__fmul_rn(s_x[i], r), w_norm[i]);
        }
    }
}
#endif

static int cc_ink2_embd_q8(CcBuf *emb_q8, CcBuf *ids, CcBuf *prm, int nw_off, CcBuf *y, int S, float eps) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c || !emb_q8 || !ids || !y || S < 0 || S > 65535) return 0;
    if (S == 0) return 1;
    if ((size_t)S * sizeof(int) > ids->bytes || (size_t)S * 2304 * sizeof(float) > y->bytes) return 0;
    const float *wn = nullptr;
    if (nw_off >= 0) {
        if (!prm || (size_t)(nw_off + 2304) * sizeof(float) > prm->bytes) return 0;
        wn = fp(prm) + nw_off;
    }
    if (ink2_prefill_kv16_direct_on())
        coli_launch(ccg_ink2_embd_q8_fast_k, (unsigned)S, 256, 0, c->stream,
                    reinterpret_cast<const uint8_t *>(fp(emb_q8)), reinterpret_cast<const int *>(fp(ids)), wn, fpw(y), eps);
    else
        coli_launch(ccg_ink2_embd_q8_k, (unsigned)S, 256, 0, c->stream,
                    reinterpret_cast<const uint8_t *>(fp(emb_q8)), reinterpret_cast<const int *>(fp(ids)), wn, fpw(y), eps);
    return launched(c, "ink2 embd q8");
#else
    (void)emb_q8; (void)ids; (void)prm; (void)nw_off; (void)y; (void)S; (void)eps; return 0;
#endif
}
