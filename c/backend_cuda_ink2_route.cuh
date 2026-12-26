/* backend_cuda_ink2_route.cuh -- the prompt's routing on the device, included by backend_cuda.cu after the
 * projections: each row's top 8 (ties to the lowest expert), then the
 * counts and the placement of the rows by expert, for one window or for the super-batch of several. */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)

/* ---- one window: the top 8, the counts, the placement -------------------------------------------- */

__global__ static void __launch_bounds__(128) ink2_pf_route_128_k(
        const float *__restrict__ lg, const float *__restrict__ rbias,
        int *__restrict__ ids, float *__restrict__ weff, int S, float rscale) {
    COLI_PDL_WAIT();
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int s = (int)blockIdx.x * 4 + warp;
    if (s >= S) return;
    const float *lgr = lg + (size_t)s * 128;
    float sig[4], sc[4];
    bool taken[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const int e = k * 32 + lane;
        const float sg = 1.f / (1.f + expf(-lgr[e]));
        sig[k] = sg;
        sc[k] = __fadd_rn(sg, rbias[e]);
        taken[k] = false;
    }
    int picks[8];
    float psig[8];
    #pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        float bv = -1e30f;
        int bi = -1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int e = k * 32 + lane;
            if (!taken[k] && sc[k] > bv) { bv = sc[k]; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        const int chosen = (bi >= 0) ? bi : kk;
        picks[kk] = chosen;
        const int owner_lane = chosen & 31, owner_k = chosen >> 5;
        float sv = 0.f;
        if (lane == owner_lane) {
            sv = (owner_k == 0) ? sig[0] : (owner_k == 1) ? sig[1] : (owner_k == 2) ? sig[2] : sig[3];
            if (owner_k == 0) taken[0] = true;
            else if (owner_k == 1) taken[1] = true;
            else if (owner_k == 2) taken[2] = true;
            else taken[3] = true;
        }
        psig[kk] = __shfl_sync(0xffffffffu, sv, owner_lane);
    }
    if (lane < 8) {
        float sum = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) sum = __fadd_rn(sum, psig[kk]);
        const int e = picks[lane];
        float w = psig[lane];
        if (sum > 0.f) w = w / sum;
        w = w * rscale;
        ids[(size_t)s * 8 + lane] = e;
        weff[(size_t)s * 8 + lane] = w;
    }
}
__global__ static void __launch_bounds__(256) ink2_pf_cnt_ofs_k(
        const int *__restrict__ ids, int *__restrict__ cnt_out, int *__restrict__ d_cur,
        uint8_t *__restrict__ d_bige, int tot) {
    COLI_PDL_WAIT();
    __shared__ int s_cnt[128], s_wsum[4];
    const int tid = (int)threadIdx.x;
    if (tid < 128) s_cnt[tid] = 0;
    __syncthreads();
    for (int j = tid; j < tot; j += 256) atomicAdd(&s_cnt[ids[j]], 1);
    __syncthreads();
    int my_c = 0;
    if (tid < 128) {
        const int lane = tid & 31, warp = tid >> 5;
        my_c = s_cnt[tid];
        int v = my_c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, v, off);
            if (lane >= off) v += n;
        }
        if (lane == 31) s_wsum[warp] = v;
        __syncwarp();
        s_cnt[tid] = v - my_c;
    }
    __syncthreads();
    if (tid < 128) {
        const int warp = tid >> 5;
        int base = 0;
        for (int w = 0; w < warp; w++) base += s_wsum[w];
        const int ofs = base + s_cnt[tid];
        cnt_out[tid] = my_c;
        d_cur[tid] = ofs;
        d_bige[tid] = (uint8_t)(my_c >= 16);
    }
}
__global__ static void __launch_bounds__(256) ink2_pf_place_k(
        const int *__restrict__ ids, int *__restrict__ cur,
        int *__restrict__ tok_of_pos, int *__restrict__ exp_of_pos, int *__restrict__ pos_of_rk, int tot) {
    COLI_PDL_WAIT();
    const int j = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (j >= tot) return;
    const int e = ids[j];
    const int pos = atomicAdd(&cur[e], 1);
    tok_of_pos[pos] = j >> 3;
    exp_of_pos[pos] = e;
    pos_of_rk[j] = pos;
}
struct Ink2PfDroutePtrs {
    int *ids, *tok, *exp, *pos, *cur;
    float *weff;
    uint8_t *bige;
    size_t bytes;
};
/* Before the allocation, reserve the same bytes without forming any addresses. */
template <typename T>
static inline void ink2_pf_route_field(T *&field, char *base, size_t &offset, size_t bytes) {
    field = base ? reinterpret_cast<T *>(base + offset) : nullptr;
    offset += bytes;
}
static inline Ink2PfDroutePtrs ink2_pf_droute_layout(void *base, int S) {
    const size_t tot = (size_t)S * 8u;
    const size_t n4  = ((tot * sizeof(int)) + 15u) & ~(size_t)15u;
    char *p = (char *)base;
    Ink2PfDroutePtrs r{};
    size_t o = 0;
    ink2_pf_route_field(r.ids,  p, o, n4);
    ink2_pf_route_field(r.weff, p, o, n4);
    ink2_pf_route_field(r.tok,  p, o, n4);
    ink2_pf_route_field(r.exp,  p, o, n4);
    ink2_pf_route_field(r.pos,  p, o, n4);
    ink2_pf_route_field(r.cur,  p, o, 128u * sizeof(int));
    ink2_pf_route_field(r.bige, p, o, 128u);
    r.bytes = (o + 255u) & ~(size_t)255u;
    return r;
}

extern "C" int coli_cuda_ink2_pf_route_dev_async(int device, const float *lg, const float *rbias, int *cnt_out,
                                                 const CcInk2PfRouteDev *p, void *stream) {
    if (fault_injected()) return 0;
    if (!lg || !rbias || !cnt_out || !p || p->S < 1 || p->E != 128 || p->K != 8) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    const size_t need = ink2_pf_droute_layout(nullptr, p->S).bytes;
    if (!ink2_pf_reserve_droute(ctx, need, st)) return 0;
    Ink2PfDroutePtrs dr = ink2_pf_droute_layout(ctx->ink2_pf_droute, p->S);
    const int tot = p->S * 8;
    coli_launch(ink2_pf_route_128_k, (unsigned)((p->S + 3) / 4), 128, 0, st, lg, rbias, dr.ids, dr.weff, p->S, p->rscale);
    coli_launch(ink2_pf_cnt_ofs_k, 1u, 256, 0, st, dr.ids, cnt_out, dr.cur, dr.bige, tot);
    coli_launch(ink2_pf_place_k, (unsigned)((tot + 255) / 256), 256, 0, st, dr.ids, dr.cur, dr.tok, dr.exp, dr.pos, tot);
    return cuda_ok(cudaGetLastError(), "ink2 pf route dev launch");
}
#else
#endif
