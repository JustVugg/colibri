/* cuda_ink2c_proj.cuh -- the projections and the loop gate on the chain, included by cuda_inkc.cuh after the
 * convolutions: a decode row's loop gate and projections (its three gates in two launches, two GEMVs in one), and
 * the prompt's projections, which run on the backend (backend_cuda_ink2_proj.cuh). */

/* ---- a decode row's loop gate and projections ---------------------------------------------------- */

/* Fused FP32 loop-gate up-projections (I == 64, S <= 8) + CC_EW_LOOPGATE:
 * exact quant_matmul 256-thread binary reduction order (p[l] + p[l+32], then 16..1) + cc_ew_k(13).
 * No __restrict__ on h/y because y may alias h (in-place Q/MLP gate). */
template<class W>
__global__ static void __launch_bounds__(256)
ccg_ink2_loopgate_f32_k(const float *__restrict__ z, const W *__restrict__ wf, const W *__restrict__ wg,
                        const float *h, const float *__restrict__ msg, float *y, int O) {
    COLI_PDL_WAIT();
    __shared__ float zs[64];
    const int tid = (int)threadIdx.x, s = (int)blockIdx.y;
    if (tid < 64) zs[tid] = z[(size_t)s * 64 + tid];
    __syncthreads();
    const int wp = tid >> 5, ln = tid & 31;
    const int o = (int)blockIdx.x * 8 + wp;
    if (o >= O) return;
    const W *wfr = wf + (size_t)o * 64;
    const W *wgr = wg + (size_t)o * 64;
    const float z0 = zs[ln], z1 = zs[ln + 32];
    float fa = __fadd_rn(__fmaf_rn(z0, ink2_gate_weight(wfr[ln]), 0.f), __fmaf_rn(z1, ink2_gate_weight(wfr[ln + 32]), 0.f));
    float ga = __fadd_rn(__fmaf_rn(z0, ink2_gate_weight(wgr[ln]), 0.f), __fmaf_rn(z1, ink2_gate_weight(wgr[ln + 32]), 0.f));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        fa = __fadd_rn(fa, ccg_shfl_down(fa, off));
        ga = __fadd_rn(ga, ccg_shfl_down(ga, off));
    }
    if (ln == 0) {
        const size_t idx = (size_t)s * O + o;
        const float hv = h[idx];
        y[idx] = (1.f - tanhf(fa)) * hv + tanhf(ga) * msg[idx];
    }
}

static int cc_ink2_loopgate(ColiCudaTensor *tf, ColiCudaTensor *tg, CcBuf *z, CcBuf *h, CcBuf *msg, CcBuf *y, int S) {
    CcCtx *c = live();
    if (!c || !tf || !tg || !z || !h || !msg || !y || S < 1 || S > 8) return 0;
    int ff = 0, If = 0, Of = 0, fg = 0, Ig = 0, Og = 0;
    if (!coli_cuda_tensor_shape(tf, &ff, &If, &Of) || !coli_cuda_tensor_shape(tg, &fg, &Ig, &Og)) return 0;
    if (ff != 0 || fg != 0 || If != 64 || Ig != 64 || Of != Og || Of < 1 ||
        coli_cuda_tensor_device(tf) != c->device || coli_cuda_tensor_device(tg) != c->device) return 0;
    const void *wf = nullptr, *wg = nullptr;
    if (!coli_cuda_tensor_dev(tf, &wf, nullptr, nullptr) || !coli_cuda_tensor_dev(tg, &wg, nullptr, nullptr) || !wf || !wg) return 0;
    if ((size_t)S * 64 * 4 > z->bytes || (size_t)S * Of * 4 > h->bytes ||
        (size_t)S * Of * 4 > msg->bytes || (size_t)S * Of * 4 > y->bytes) return 0;
    g_st.matmuls += 2;
    const uint16_t *bf = coli_cuda_ink2_exact_bf16(tf), *bg = coli_cuda_ink2_exact_bf16(tg);
    dim3 grid((unsigned)((Of + 7) / 8), (unsigned)S);
    if (bf && bg && S == 1 && cc_ink2_l4_s1())
        coli_launch(ccg_ink2_loopgate_f32_k<uint16_t>, grid, 256, 0, c->stream, fp(z), bf, bg, fp(h), fp(msg), fpw(y), Of);
    else
        coli_launch(ccg_ink2_loopgate_f32_k<float>, grid, 256, 0, c->stream, fp(z), (const float *)wf, (const float *)wg,
                    fp(h), fp(msg), fpw(y), Of);
    return launched(c, "ink2 loopgate");
}

static int cc_ink2_qkrvag_s1(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv, ColiCudaTensor *tr, ColiCudaTensor *tag,
                             CcBuf *xq, CcBuf *xk, CcBuf *xv, CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !tq || !tk || !tv || !tr || !tag || !xq || !xk || !xv || !yq || !ykv || !yr || !ygt) return -1;
    int fq = 0, Iq = 0, Oq = 0, fk = 0, Ik = 0, Ok = 0, fv = 0, Iv = 0, Ov = 0, fr = 0, Ir = 0, Or = 0, fg = 0, Ig = 0, Og = 0;
    if (!coli_cuda_tensor_shape(tq, &fq, &Iq, &Oq) || !coli_cuda_tensor_shape(tk, &fk, &Ik, &Ok) ||
        !coli_cuda_tensor_shape(tv, &fv, &Iv, &Ov) || !coli_cuda_tensor_shape(tr, &fr, &Ir, &Or) ||
        !coli_cuda_tensor_shape(tag, &fg, &Ig, &Og)) return -1;
    if (fq != 108 || fk != 108 || fv != 108 || fr != 108 || fg != 108 ||
        Ik != Iq || Iv != Iq || Ir != Iq || Ig != Iq ||
        coli_cuda_tensor_device(tq) != c->device || coli_cuda_tensor_device(tk) != c->device ||
        coli_cuda_tensor_device(tv) != c->device || coli_cuda_tensor_device(tr) != c->device ||
        coli_cuda_tensor_device(tag) != c->device) return -1;
    if ((size_t)Iq * 4 > xq->bytes || (size_t)Iq * 4 > xk->bytes || (size_t)Iq * 4 > xv->bytes ||
        (size_t)Oq * 4 > yq->bytes || (size_t)Ok * 4 > ykv->bytes ||
        vs_off > ykv->bytes / 4 || (size_t)Ov > ykv->bytes / 4 - vs_off ||
        (size_t)Or * 4 > yr->bytes || (size_t)Og * 4 > ygt->bytes) return -1;
    const int r = coli_cuda_ink2_qkrvag_s1_async(tq, tk, tv, tr, tag, fp(xq), fp(xk), fp(xv),
                                                 fpw(yq), fpw(ykv), fpw(ykv) + vs_off, fpw(yr), fpw(ygt), (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 5; g_st.ops++;
    return 1;
}
static int cc_ink2_q8_s1_preq(ColiCudaTensor *t, CcBuf *xq8, CcBuf *y) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !t || !xq8 || !y) return -1;
    int fmt = 0, I = 0, O = 0;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || fmt != 108 || I < 32 || (I & 31) || O < 1 ||
        coli_cuda_tensor_device(t) != c->device) return -1;
    const size_t need_q8 = (size_t)ccg_bd_xq_row(I) * 16 + (size_t)(I >> 5) * 4;
    if (xq8->bytes < need_q8 || (size_t)O * 4 > y->bytes) return -1;
    const int r = coli_cuda_ink2_q8_s1_preq_async(t, (const void *)fp(xq8), fpw(y), (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 1; g_st.ops++;
    return 1;
}
static int cc_ink2_qkrvag_s1_preq(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv, ColiCudaTensor *tr, ColiCudaTensor *tag,
                                  CcBuf *xq8, int nmat, CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !tq || !tk || !tv || !tr || !tag || !xq8 || (nmat != 1 && nmat != 3) || !yq || !ykv || !yr || !ygt) return -1;
    int fq = 0, Iq = 0, Oq = 0, fk = 0, Ik = 0, Ok = 0, fv = 0, Iv = 0, Ov = 0, fr = 0, Ir = 0, Or = 0, fg = 0, Ig = 0, Og = 0;
    if (!coli_cuda_tensor_shape(tq, &fq, &Iq, &Oq) || !coli_cuda_tensor_shape(tk, &fk, &Ik, &Ok) ||
        !coli_cuda_tensor_shape(tv, &fv, &Iv, &Ov) || !coli_cuda_tensor_shape(tr, &fr, &Ir, &Or) ||
        !coli_cuda_tensor_shape(tag, &fg, &Ig, &Og)) return -1;
    if (fq != 108 || fk != 108 || fv != 108 || fr != 108 || fg != 108 ||
        Ik != Iq || Iv != Iq || Ir != Iq || Ig != Iq ||
        coli_cuda_tensor_device(tq) != c->device || coli_cuda_tensor_device(tk) != c->device ||
        coli_cuda_tensor_device(tv) != c->device || coli_cuda_tensor_device(tr) != c->device ||
        coli_cuda_tensor_device(tag) != c->device) return -1;
    const size_t need_q8 = (size_t)nmat * ((size_t)ccg_bd_xq_row(Iq) * 16 + (size_t)(Iq >> 5) * 4);
    if (xq8->bytes < need_q8 || (size_t)Oq * 4 > yq->bytes || (size_t)Ok * 4 > ykv->bytes ||
        vs_off > ykv->bytes / 4 || (size_t)Ov > ykv->bytes / 4 - vs_off ||
        (size_t)Or * 4 > yr->bytes || (size_t)Og * 4 > ygt->bytes) return -1;
    const int r = coli_cuda_ink2_qkrvag_s1_preq_async(tq, tk, tv, tr, tag, (const void *)fp(xq8), nmat,
                                                      fpw(yq), fpw(ykv), fpw(ykv) + vs_off, fpw(yr), fpw(ygt), (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 5; g_st.ops++;
    return 1;
}

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
// state and message keep their own reductions. Every output block computes
// the same two norms before its row of the 4608 -> 64 gate matrix.
template<bool FAULT, class W>
__global__ static void __launch_bounds__(256)
ink2_norm_gate_down_s1_k(const float *h, const float *msg, const W *w, float *z, float eps) {
    COLI_PDL_WAIT();
    __shared__ float2 norms[256];
    __shared__ float partial[256];
    const int t = threadIdx.x, o = blockIdx.x;
    float x[9], m[9], sh = 0.f, sm = 0.f;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        x[j] = h[t + 256 * j];
        m[j] = msg[t + 256 * j];
        sh += x[j] * x[j];
        sm += m[j] * m[j];
    }
    norms[t] = make_float2(sh, sm);
    __syncthreads();
    if (t < 32) {
        const float2 a = norms[t + 128], b = norms[t + 64], c = norms[t + 192];
        const float2 d = norms[t + 32], e = norms[t + 160], f = norms[t + 96], g = norms[t + 224];
        sh = ((sh + a.x) + (b.x + c.x)) + ((d.x + e.x) + (f.x + g.x));
        sm = ((sm + a.y) + (b.y + c.y)) + ((d.y + e.y) + (f.y + g.y));
        #pragma unroll
        for (int off = 16; off; off >>= 1) {
            sh += ccg_shfl_down(sh, off);
            sm += ccg_shfl_down(sm, off);
        }
        if (!t) norms[0] = make_float2(1.f / sqrtf(sh / 2304.f + eps),
                                        1.f / sqrtf((FAULT ? sh : sm) / 2304.f + eps));
    }
    __syncthreads();
    const float rh = norms[0].x, rm = norms[0].y;
    const W *wr = w + (size_t)o * 4608;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 9; ++j) sum = fmaf(__fmul_rn(x[j], rh), ink2_gate_weight(wr[t + j * 256]), sum);
    #pragma unroll
    for (int j = 0; j < 9; ++j) sum = fmaf(__fmul_rn(m[j], rm), ink2_gate_weight(wr[t + (j + 9) * 256]), sum);
    if (t >= 32) partial[t] = sum;
    __syncthreads();
    if (t < 32) {
        const float s0 = (sum + partial[t + 128]) + (partial[t + 64] + partial[t + 192]);
        const float s1 = (partial[t + 32] + partial[t + 160]) + (partial[t + 96] + partial[t + 224]);
        sum = s0 + s1;
        #pragma unroll
        for (int off = 16; off; off >>= 1) sum += ccg_shfl_down(sum, off);
        if (!t) z[o] = sum;
    }
}

#endif

static int cc_ink2_norm_gate_s1(ColiCudaTensor *weights, CcBuf *h, CcBuf *msg, CcBuf *z, float eps) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c) return 0;
    int fmt, I, O;
    const void *w = nullptr;
    if (!cc_ink2_l4_s1() || !weights || !h || !msg || !z || !coli_cuda_tensor_shape(weights, &fmt, &I, &O) ||
        fmt != 0 || I != 4608 || O != 64 || coli_cuda_tensor_device(weights) != c->device ||
        h->bytes < 2304 * sizeof(float) || msg->bytes < 2304 * sizeof(float) || z->bytes < 64 * sizeof(float) ||
        !coli_cuda_tensor_dev(weights, &w, nullptr, nullptr) || !w) return -1;
#ifdef COLI_INK2_TEST_NORM_GATE_FAULT
    constexpr bool fault = true;
#else
    constexpr bool fault = false;
#endif
    const uint16_t *bf = coli_cuda_ink2_exact_bf16(weights);
    if (bf)
        coli_launch((ink2_norm_gate_down_s1_k<fault, uint16_t>), 64, 256, 0, c->stream, fp(h), fp(msg), bf, fpw(z), eps);
    else
        coli_launch((ink2_norm_gate_down_s1_k<fault, float>), 64, 256, 0, c->stream, fp(h), fp(msg), (const float *)w, fpw(z), eps);
    g_st.matmuls++;
    return launched(c, "ink2 norm gate s1");
#else
    (void)weights; (void)h; (void)msg; (void)z; (void)eps;
    return -1;
#endif
}

/* ---- the prompt's projections (on the backend) --------------------------------------------------- */

static int cc_ink2_qkrvag_pf(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv, ColiCudaTensor *tr, ColiCudaTensor *tag,
                             CcBuf *xq, CcBuf *xk, CcBuf *xv, CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt, int S) {
    CcCtx *c = live();
    if (!c || !tq || !tk || !tv || !tr || !tag || !xq || !xk || !xv || !yq || !ykv || !yr || !ygt || S <= 8) return -1;
    int fq = 0, Iq = 0, Oq = 0, fk = 0, Ik = 0, Ok = 0, fv = 0, Iv = 0, Ov = 0, fr = 0, Ir = 0, Or = 0, fg = 0, Ig = 0, Og = 0;
    if (!coli_cuda_tensor_shape(tq, &fq, &Iq, &Oq) || !coli_cuda_tensor_shape(tk, &fk, &Ik, &Ok) ||
        !coli_cuda_tensor_shape(tv, &fv, &Iv, &Ov) || !coli_cuda_tensor_shape(tr, &fr, &Ir, &Or) ||
        !coli_cuda_tensor_shape(tag, &fg, &Ig, &Og)) return -1;
    if (fq != 108 || fk != 108 || fv != 108 || fr != 108 || fg != 108 ||
        Ik != Iq || Iv != Iq || Ir != Iq || Ig != Iq ||
        coli_cuda_tensor_device(tq) != c->device || coli_cuda_tensor_device(tk) != c->device ||
        coli_cuda_tensor_device(tv) != c->device || coli_cuda_tensor_device(tr) != c->device ||
        coli_cuda_tensor_device(tag) != c->device) return -1;
    if ((size_t)S * Iq * 4 > xq->bytes || (size_t)S * Iq * 4 > xk->bytes || (size_t)S * Iq * 4 > xv->bytes ||
        (size_t)S * Oq * 4 > yq->bytes || (size_t)S * Ok * 4 > ykv->bytes ||
        vs_off > ykv->bytes / 4 || (size_t)S * Ov > ykv->bytes / 4 - vs_off ||
        (size_t)S * Or * 4 > yr->bytes || (size_t)S * Og * 4 > ygt->bytes) return -1;
    const int r = coli_cuda_ink2_qkrvag_pf_async(tq, tk, tv, tr, tag, fp(xq), fp(xk), fp(xv),
                                                 fpw(yq), fpw(ykv), fpw(ykv) + vs_off, fpw(yr), fpw(ygt), S, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 5; g_st.ops++;
    return 1;
}
static int cc_ink2_qkrvag_f16x_ok_(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                   ColiCudaTensor *tr, ColiCudaTensor *tag, int S) {
    CcCtx *c = live();
    if (!c || !tq || coli_cuda_tensor_device(tq) != c->device) return 0;
    return coli_cuda_ink2_qkrvag_f16x_ok(tq, tk, tv, tr, tag, S);
}
static int cc_ink2_qkrvag_f16x_pf_(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                   ColiCudaTensor *tr, ColiCudaTensor *tag,
                                   CcBuf *xhq, size_t xhq_h_off, CcBuf *xhk, size_t xhk_h_off, CcBuf *xhv, size_t xhv_h_off,
                                   CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt, int S) {
    CcCtx *c = live();
    const int nS = S < 0 ? -S : S;
    if (!c || !tq || !tk || !tv || !tr || !tag || !xhq || !yq || !ykv || !yr || !ygt || nS <= 8) return -1;
    int fq = 0, Iq = 0, Oq = 0, fk = 0, Ik = 0, Ok = 0, fv = 0, Iv = 0, Ov = 0, fr = 0, Ir = 0, Or = 0, fg = 0, Ig = 0, Og = 0;
    if (!coli_cuda_tensor_shape(tq, &fq, &Iq, &Oq) || !coli_cuda_tensor_shape(tk, &fk, &Ik, &Ok) ||
        !coli_cuda_tensor_shape(tv, &fv, &Iv, &Ov) || !coli_cuda_tensor_shape(tr, &fr, &Ir, &Or) ||
        !coli_cuda_tensor_shape(tag, &fg, &Ig, &Og)) return -1;
    if (Ik != Iq || Iv != Iq || Ir != Iq || Ig != Iq ||
        coli_cuda_tensor_device(tq) != c->device || coli_cuda_tensor_device(tk) != c->device ||
        coli_cuda_tensor_device(tv) != c->device || coli_cuda_tensor_device(tr) != c->device ||
        coli_cuda_tensor_device(tag) != c->device) return -1;
    const size_t nh = (size_t)nS * (size_t)Iq;
    if ((xhq_h_off + nh) * 2 > xhq->bytes ||
        (xhk && (xhk_h_off + nh) * 2 > xhk->bytes) ||
        (xhv && (xhv_h_off + nh) * 2 > xhv->bytes) ||
        (size_t)nS * Oq * 4 > yq->bytes || (size_t)nS * Ok * 4 > ykv->bytes ||
        vs_off > ykv->bytes / 4 || (size_t)nS * Ov > ykv->bytes / 4 - vs_off ||
        (size_t)nS * Or * 4 > yr->bytes || (size_t)nS * Og * 4 > ygt->bytes) return -1;
    const void *hq = (const __half *)fp(xhq) + xhq_h_off;
    const void *hk = xhk ? (const void *)((const __half *)fp(xhk) + xhk_h_off) : hq;
    const void *hv = xhv ? (const void *)((const __half *)fp(xhv) + xhv_h_off) : hq;
    const int r = coli_cuda_ink2_qkrvag_f16x_pf_async(tq, tk, tv, tr, tag, hq, hk, hv,
                                                      fpw(yq), fpw(ykv), fpw(ykv) + vs_off, fpw(yr), fpw(ygt), S, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 5; g_st.ops++;
    return 1;
}
static int cc_ink2_q8_f16x_ok_(ColiCudaTensor *t, int S) {
    CcCtx *c = live();
    if (!c || !t || coli_cuda_tensor_device(t) != c->device) return 0;
    return coli_cuda_ink2_q8_f16x_ok(t, S);
}
static int cc_ink2_q8_gemm_f16x_pf_(ColiCudaTensor *t, CcBuf *xh, size_t xh_h_off, CcBuf *y, size_t yo, int S) {
    CcCtx *c = live();
    const int nS = S < 0 ? -S : S;
    if (!c || !t || !xh || !y || nS <= 8 || coli_cuda_tensor_device(t) != c->device) return -1;
    int fmt = 0, I = 0, O = 0;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || I < 1 || O < 1) return -1;
    if ((xh_h_off + (size_t)nS * (size_t)I) * 2 > xh->bytes ||
        yo > y->bytes / 4 || (size_t)nS * (size_t)O > y->bytes / 4 - yo) return -1;
    const int r = coli_cuda_ink2_q8_gemm_f16x_pf_async(t, (const __half *)fp(xh) + xh_h_off, fpw(y) + yo, S, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 1; g_st.ops++;
    return 1;
}
static int cc_ink2_loopgate_pf(ColiCudaTensor *tdown, ColiCudaTensor *tf, ColiCudaTensor *tg,
                               CcBuf *h, CcBuf *msg, CcBuf *lz, CcBuf *y, int S, float eps) {
    CcCtx *c = live();
    if (!c || !tdown || !tf || !tg || !h || !msg || !lz || !y || S <= 8) return -1;
    int fd = 0, Id = 0, Od = 0, ff = 0, If = 0, Of = 0, fg = 0, Ig = 0, Og = 0;
    if (!coli_cuda_tensor_shape(tdown, &fd, &Id, &Od) || !coli_cuda_tensor_shape(tf, &ff, &If, &Of) ||
        !coli_cuda_tensor_shape(tg, &fg, &Ig, &Og)) return -1;
    if (fd != 0 || ff != 0 || fg != 0 || Id != 4608 || Od != 64 || If != 64 || Of != 2304 || Ig != 64 || Og != 2304 ||
        coli_cuda_tensor_device(tdown) != c->device || coli_cuda_tensor_device(tf) != c->device ||
        coli_cuda_tensor_device(tg) != c->device) return -1;
    if ((size_t)S * 2304 * 4 > h->bytes || (size_t)S * 2304 * 4 > msg->bytes ||
        (size_t)S * 64 * 4 > lz->bytes || (size_t)S * 2304 * 4 > y->bytes) return -1;
    const int r = coli_cuda_ink2_loopgate_pf_async(tdown, tf, tg, fp(h), fp(msg), fpw(lz), fpw(y), S, eps, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 3; g_st.ops++;
    return 1;
}
static int cc_ink2_f32_gemm_pf(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S) {
    CcCtx *c = live();
    if (!c || !t || !x || !y || S <= 8) return -1;
    int fmt = 0, I = 0, O = 0;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || fmt != 0 || I < 4 || (I & 3) || O < 1 ||
        coli_cuda_tensor_device(t) != c->device) return -1;
    if (xo > x->bytes / 4 || (size_t)S * I > x->bytes / 4 - xo ||
        yo > y->bytes / 4 || (size_t)S * O > y->bytes / 4 - yo) return -1;
    const int r = coli_cuda_ink2_f32_gemm_pf_async(t, fp(x) + xo, fpw(y) + yo, S, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 1; g_st.ops++;
    return 1;
}
static int cc_ink2_f32_gemm_norm_pf(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *w_norm, int wn_off,
                                    CcBuf *r_norm, int rn_off, CcBuf *y, size_t yo, int S) {
    CcCtx *c = live();
    if (!c || !t || S <= 8) return -1;
    int fmt = 0, I = 0, O = 0;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || fmt != 0 || I < 16 || (I & 15) || O < 1 ||
        coli_cuda_tensor_device(t) != c->device) return -1;
    if (!y) return coli_cuda_ink2_f32_gemm_norm_pf_async(t, nullptr, nullptr, nullptr, nullptr, S, (void *)c->stream);
    if (!x || !w_norm || !r_norm || wn_off < 0 || rn_off < 0) return -1;
    if (xo > x->bytes / 4 || (size_t)S * I > x->bytes / 4 - xo ||
        (size_t)(wn_off + I) > w_norm->bytes / 4 ||
        (size_t)(rn_off + S) > r_norm->bytes / 4 ||
        yo > y->bytes / 4 || (size_t)S * O > y->bytes / 4 - yo) return -1;
    const int r = coli_cuda_ink2_f32_gemm_norm_pf_async(
        t, fp(x) + xo, fp(w_norm) + wn_off, fp(r_norm) + rn_off, fpw(y) + yo, S, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 1; g_st.ops++;
    return 1;
}
static int cc_ink2_f32_gemm_norm3_pf(ColiCudaTensor *const t[3], CcBuf *const x[3], CcBuf *w_norm,
                                     const int wn_off[3], CcBuf *r_norm, const int rn_off[3],
                                     CcBuf *const y[3], const size_t yo[3], int S) {
    CcCtx *c = live();
    if (!c || !t || !x || !w_norm || !wn_off || !r_norm || !rn_off || !y || !yo || S <= 8) return -1;
    int I0 = 0;
    const float *xp[3], *wnp[3], *rnp[3];
    float *yp[3];
    for (int p = 0; p < 3; p++) {
        int fmt = 0, I = 0, O = 0;
        if (!t[p] || !x[p] || !y[p] || wn_off[p] < 0 || rn_off[p] < 0 ||
            !coli_cuda_tensor_shape(t[p], &fmt, &I, &O) || fmt != 0 || I < 16 || (I & 15) || O < 1 || O > 32 ||
            coli_cuda_tensor_device(t[p]) != c->device) return -1;
        if (p == 0) I0 = I; else if (I != I0) return -1;
        if ((size_t)S * I > x[p]->bytes / 4 ||
            (size_t)(wn_off[p] + I) > w_norm->bytes / 4 ||
            (size_t)(rn_off[p] + S) > r_norm->bytes / 4 ||
            yo[p] > y[p]->bytes / 4 || (size_t)S * O > y[p]->bytes / 4 - yo[p]) return -1;
        xp[p]  = fp(x[p]);
        wnp[p] = fp(w_norm) + wn_off[p];
        rnp[p] = fp(r_norm) + rn_off[p];
        yp[p]  = fpw(y[p]) + yo[p];
    }
    const int r = coli_cuda_ink2_f32_gemm_norm3_pf_async(t, xp, wnp, rnp, yp, S, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 3; g_st.ops++;
    return 1;
}

static int cc_ink2_f32_bf16_prep(ColiCudaTensor *t, const float *host_w) {
    return t && host_w ? coli_cuda_ink2_f32_bf16_prep(t, host_w) : 0;
}
static int cc_ink2_loopgate_prep_pf(ColiCudaTensor *const *t_lg, int n_gates, int n_layers, int l_idx, int gate0,
                                    CcBuf *h0, CcBuf *h1, CcBuf *h2, CcBuf *vr_buf, CcBuf *meta_buf, int r_h_off,
                                    CcBuf *lz_buf, CcBuf *y0, CcBuf *y1, CcBuf *y2, int S) {
    CcCtx *c = live();
    if (!c || !t_lg || (n_gates != 1 && n_gates != 3) || n_layers < 1 || l_idx < 0 || l_idx >= n_layers ||
        gate0 < 0 || gate0 + n_gates > 4 || !h0 || !vr_buf || !meta_buf || r_h_off < 0 || !lz_buf || !y0 || S <= 8) return -1;
    if (n_gates == 3 && (!y1 || !y2 || y1 == y0 || y2 == y0 || y1 == y2)) return -1;
    const bool sep_h = (h1 != nullptr && h2 != nullptr);
    if (n_gates == 3 && !sep_h && (h1 != nullptr || h2 != nullptr)) return -1;
    for (int g = 0; g < n_gates; g++) {
        ColiCudaTensor *td = t_lg[g * 3 + 0], *tf = t_lg[g * 3 + 1], *tg = t_lg[g * 3 + 2];
        int fd = 0, Id = 0, Od = 0, ff = 0, If = 0, Of = 0, fg = 0, Ig = 0, Og = 0;
        if (!td || !tf || !tg ||
            !coli_cuda_tensor_shape(td, &fd, &Id, &Od) ||
            !coli_cuda_tensor_shape(tf, &ff, &If, &Of) ||
            !coli_cuda_tensor_shape(tg, &fg, &Ig, &Og)) return -1;
        if (fd != 0 || ff != 0 || fg != 0 || Id != 4608 || Od != 64 || If != 64 || Of != 2304 || Ig != 64 || Og != 2304 ||
            coli_cuda_tensor_device(td) != c->device || coli_cuda_tensor_device(tf) != c->device ||
            coli_cuda_tensor_device(tg) != c->device) return -1;
    }
    const size_t hb = (size_t)S * 2304 * 4;
    const int n_rh = (n_gates == 3 && sep_h) ? 3 : 1;
    if (hb > h0->bytes || (sep_h && (hb > h1->bytes || hb > h2->bytes)) ||
        2 * hb > vr_buf->bytes ||
        (size_t)12 * n_layers * S * 4 > meta_buf->bytes ||
        (size_t)(r_h_off + n_rh * S) * 4 > meta_buf->bytes ||
        (size_t)n_gates * S * 64 * 4 > lz_buf->bytes ||
        hb > y0->bytes || (n_gates == 3 && (hb > y1->bytes || hb > y2->bytes))) return -1;
    const int r = coli_cuda_ink2_loopgate_prep_pf_async(
        t_lg, n_gates, n_layers, l_idx, gate0,
        fp(h0), sep_h ? fp(h1) : nullptr, sep_h ? fp(h2) : nullptr,
        fp(vr_buf), fp(meta_buf), r_h_off,
        fpw(lz_buf), fpw(y0), n_gates == 3 ? fpw(y1) : nullptr, n_gates == 3 ? fpw(y2) : nullptr,
        S, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 3 * n_gates; g_st.ops++;
    return 1;
}

#undef ccg_shfl_down
