/* backend_cuda_ink2_route.cuh -- the prompt's routing on the device, included by backend_cuda.cu after the
 * projections: each row's top 8 (ties to the lowest expert), then the
 * counts and the placement of the rows by expert, for one window or for the super-batch of several. */

/* ---- the super-batch's counts and placement ------------------------------------------------------ */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__global__ static void __launch_bounds__(256) ink2_pf_cnt_zero_k(
        const int *__restrict__ ids_tmp, int *__restrict__ cnt_out, int *__restrict__ d_cur_zero, int tot) {
    COLI_PDL_WAIT();
    __shared__ int s_cnt[128];
    const int tid = (int)threadIdx.x;
    if (tid < 128) s_cnt[tid] = 0;
    __syncthreads();
    for (int j = tid; j < tot; j += 256) atomicAdd(&s_cnt[ids_tmp[j]], 1);
    __syncthreads();
    if (tid < 128) {
        cnt_out[tid] = s_cnt[tid];
        d_cur_zero[tid] = 0;
    }
}

__global__ static void __launch_bounds__(256) ink2_pf_place_rel_k(
        const int *__restrict__ ids_tmp, int *__restrict__ d_cur_zero,
        int *__restrict__ pos_vm, size_t pos_off, int tot) {
    COLI_PDL_WAIT();
    const int j = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (j >= tot) return;
    const int e = ids_tmp[j];
    const int rel = atomicAdd(&d_cur_zero[e], 1);
    pos_vm[pos_off + (size_t)j] = (e << 16) | (rel & 0xffff);
}

/* In-place O(1) super-batch permutation: converts per-window (e<<16)|rel in pos_vm into global super-batch spos
 * and populates tok_vm[spos] = row_ofs[w] + s_in_win (no tok/pos uploads from the host; deterministic). */
__global__ static void __launch_bounds__(256) ink2_pf_remap_super_k(
        int *__restrict__ pos_vm, int *__restrict__ tok_vm,
        const int *__restrict__ super_base, const int *__restrict__ win_ofs,
        int n_wins, int tot_sb) {
    COLI_PDL_WAIT();
    __shared__ int s_base[INK2_VM_MAX_WINS * 128];
    __shared__ int s_rofs[INK2_VM_MAX_WINS + 1];
    const int tid = (int)threadIdx.x;
    const int nb = n_wins * 128;
    for (int k = tid; k < nb; k += 256) s_base[k] = super_base[k];
    if (tid <= n_wins) s_rofs[tid] = win_ofs[tid];
    __syncthreads();

    const bool unif = (n_wins <= 1) || (s_rofs[1] > 0 && s_rofs[n_wins - 1] == (n_wins - 1) * s_rofs[1]);
    const int w0_rows = s_rofs[1];
    const int stride = (int)gridDim.x * 256;
    for (int idx = (int)blockIdx.x * 256 + tid; idx < tot_sb; idx += stride) {
        const int tok_g = idx >> 3;
        int lo = 0;
        if (unif) {
            if (n_wins > 1) {
                lo = tok_g / w0_rows;
                if (lo >= n_wins) lo = n_wins - 1;
            }
        } else {
            int hi = n_wins - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (s_rofs[mid] <= tok_g) lo = mid;
                else hi = mid - 1;
            }
        }
        const int code = pos_vm[idx];
        const int e = (code >> 16) & 127;
        const int rel = code & 0xffff;
        const int spos = s_base[lo * 128 + e] + rel;
        pos_vm[idx] = spos;
        tok_vm[spos] = tok_g;
    }
}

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
extern "C" int coli_cuda_ink2_pf_router_fused_async(ColiCudaTensor *, const float *, const float *, const float *, const float *, int *,
                                                    const CcInk2PfRouteWin *, int, void *) { return -1; }
#endif

/* ---- several windows, visit-major ---------------------------------------------------------------- */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* routing over several windows, visit-major: super-waves of equivalent windows, mo_win kept in L2 */
struct Ink2PfVmDroutePtrs {
    int   *ids_tmp, *cur_tmp;
    float *weff;
    int   *pos, *tok;
    size_t bytes;
};
static inline Ink2PfVmDroutePtrs ink2_pf_vm_droute_layout(void *base, int max_rows) {
    const size_t tot_max = (size_t)max_rows * 8u;
    const size_t n4      = ((tot_max * sizeof(int)) + 255u) & ~(size_t)255u;
    char *p = static_cast<char *>(base);
    Ink2PfVmDroutePtrs r{};
    size_t o = 0;
    ink2_pf_route_field(r.cur_tmp, p, o, 256u * sizeof(int));
    ink2_pf_route_field(r.weff,    p, o, n4);
    ink2_pf_route_field(r.pos,     p, o, n4);
    ink2_pf_route_field(r.tok,     p, o, n4);
    /* ids_tmp is only live in Phase A (route_win) while tok is only written in Phase B (remap_super_k). */
    r.ids_tmp = r.tok;
    r.bytes   = (o + 255u) & ~(size_t)255u;
    return r;
}

/* four steps in one 128-thread kernel: the top-8 router, place_rel by atomics, cnt_w by the last CTA, and the L2
 * discard of lg and disc_d on its own ink2_sem_alloc ring; one launch instead of four, bit-identical */
__global__ static void __launch_bounds__(128, 8) ink2_pf_route_place_win_k(
        const float *__restrict__ lg, const float *__restrict__ rbias, float *__restrict__ weff_w,
        int *__restrict__ d_cur_zero, int *__restrict__ pos_vm, int *__restrict__ cnt_w,
        unsigned *__restrict__ sem_win, void *disc_d,
        size_t rk_off, int S, int gy, float rscale, int disc_lg) {
    COLI_PDL_WAIT();
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int s0 = (int)blockIdx.x * 4, s = s0 + warp;
    if (s < S) {
        const float *lgr = lg + (size_t)s * 128u;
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
        int my_pick = 0;
        float my_psig = 0.f, sum = 0.f;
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
            const int owner_lane = chosen & 31, owner_k = chosen >> 5;
            float sv = 0.f;
            if (lane == owner_lane) {
                sv = (owner_k == 0) ? sig[0] : (owner_k == 1) ? sig[1] : (owner_k == 2) ? sig[2] : sig[3];
                if (owner_k == 0) taken[0] = true;
                else if (owner_k == 1) taken[1] = true;
                else if (owner_k == 2) taken[2] = true;
                else taken[3] = true;
            }
            const float pk_sig = __shfl_sync(0xffffffffu, sv, owner_lane);
            sum = __fadd_rn(sum, pk_sig);
            if (lane == kk) { my_pick = chosen; my_psig = pk_sig; }
        }
        if (lane < 8) {
            const int e = my_pick;
            float w = my_psig;
            if (sum > 0.f) w = w / sum;
            w = w * rscale;
            const size_t j_loc = (size_t)s * 8u + (size_t)lane;
            weff_w[j_loc] = w;
            const int rel = atomicAdd(&d_cur_zero[e], 1);
            pos_vm[rk_off + j_loc] = (e << 16) | (rel & 0xffff);
        }
    }
    __syncthreads();
    const int m_cta = (S - s0 < 4) ? (S - s0) : 4;
    if (m_cta > 0) {
        if (disc_lg && (((uintptr_t)lg & 127u) == 0) && tid < 4 * m_cta) {
            ink2_discard_128b(reinterpret_cast<const char *>(lg + (size_t)s0 * 128u) + ((size_t)tid << 7));
        }
        if (disc_d && (((uintptr_t)disc_d & 127u) == 0)) {
            char *db = static_cast<char *>(disc_d) + (size_t)s0 * 9216u;
            const int tot_cl = 72 * m_cta;
            for (int cl = tid; cl < tot_cl; cl += 128) ink2_discard_128b(db + ((size_t)cl << 7));
        }
    }
    __shared__ int s_last_win;
    __threadfence();
    if (tid == 0) {
        if (gy <= 1) {
            s_last_win = 1;
        } else {
            unsigned prev_w;
            asm volatile("atom.global.acq_rel.gpu.inc.u32 %0, [%1], %2;\n"
                         : "=r"(prev_w) : "l"(sem_win), "r"((unsigned)(gy - 1)) : "memory");
            s_last_win = (prev_w == (unsigned)(gy - 1));
        }
    }
    __syncthreads();
    if (s_last_win) {
        cnt_w[tid] = d_cur_zero[tid];
        d_cur_zero[tid] = 0;
    }
}

extern "C" int coli_cuda_ink2_pf_route_win_async(int device, const float *lg, const float *rbias, int *cnt_out,
                                                 const CcInk2PfRouteWin *p, void *stream) {
    if (fault_injected()) return 0;
    if (!lg || !rbias || !cnt_out || !p || p->S < 1 || p->S > 65535 || p->E != 128 || p->K != 8 ||
        p->win_idx < 0 || p->max_wins < 1 || p->max_wins > INK2_VM_MAX_WINS || p->win_idx >= p->max_wins ||
        p->row_ofs < 0 || p->max_rows < p->row_ofs + p->S) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    const size_t need = ink2_pf_vm_droute_layout(nullptr, p->max_rows).bytes;
    if (!ink2_pf_reserve_droute(ctx, need, st)) return 0;
    ctx->ink2_vm_max_rows = p->max_rows;
    Ink2PfVmDroutePtrs dr = ink2_pf_vm_droute_layout(ctx->ink2_pf_droute, p->max_rows);
    const unsigned g_rt = (unsigned)((p->S + 3) / 4);
    const size_t rk_off = (size_t)p->row_ofs * 8u;
    float *weff_w = dr.weff + rk_off;
    int *cnt_w = cnt_out + (size_t)p->win_idx * 128u;
    if (ink2_prefill_sconv_route_on() && ctx->compute_major >= 8) {
        unsigned *sem_win = ink2_sem_alloc(ctx, 129u);
        if (sem_win) {
            int *d_cur_zero = reinterpret_cast<int *>(sem_win + 1);
            coli_launch(ink2_pf_route_place_win_k, g_rt, 128, 0, st, lg, rbias, weff_w, d_cur_zero, dr.pos, cnt_w,
                        sem_win, p->disc_d, rk_off, p->S, (int)g_rt, p->rscale, p->disc_lg);
            return cuda_ok(cudaGetLastError(), "ink2 pf route place win launch");
        }
    }
    const int tot = p->S * 8;
    coli_launch(ink2_pf_route_128_k, g_rt, 128, 0, st, lg, rbias, dr.ids_tmp, weff_w, p->S, p->rscale);
    coli_launch(ink2_pf_cnt_zero_k, 1u, 256, 0, st, dr.ids_tmp, cnt_w, dr.cur_tmp, tot);
    coli_launch(ink2_pf_place_rel_k, (unsigned)((tot + 255) / 256), 256, 0, st, dr.ids_tmp, dr.cur_tmp, dr.pos, rk_off, tot);
    return cuda_ok(cudaGetLastError(), "ink2 pf route win launch");
}

extern "C" int coli_cuda_ink2_pf_router_fused_async(ColiCudaTensor *t_rt, const float *x,
                                                    const float *w_norm, const float *r_norm,
                                                    const float *rbias, int *cnt_out,
                                                    const CcInk2PfRouteWin *p, int disc_x, void *stream) {
    if (fault_injected()) return 0;
    if (!t_rt || !p || p->S <= BD_GEMV_MAX_S || p->S > 65535 || p->E != 128 || p->K != 8 ||
        t_rt->fmt != 0 || t_rt->O != 128 || (t_rt->I & 15) || !t_rt->w_bf16_mt ||
        ((uintptr_t)t_rt->w_bf16_mt & 15) || !ink2_prefill_norm_fuse_on()) return -1;
    if (p->win_idx < 0 || p->max_wins < 1 || p->max_wins > INK2_VM_MAX_WINS || p->win_idx >= p->max_wins ||
        p->row_ofs < 0 || p->max_rows < p->row_ofs + p->S) return -1;
    static int f32t_on = -1;
    if (f32t_on < 0) { const char *e = std::getenv("COLI_CUDA_F32T"); f32t_on = !(e && *e == '0'); }
    if (!f32t_on || !ink2_prefill_bf16_on()) return -1;
    const bool norm_x = (w_norm != nullptr || r_norm != nullptr);
    if (norm_x && (!w_norm || !r_norm || !ink2_prefill_norm_fuse_on())) return -1;
    DeviceContext *ctx = find_ctx(t_rt->device);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return -1;
    if (!cnt_out) return 1; /* dry-run capability probe */
    if (!x || !rbias || ((uintptr_t)x & 15)) return -1;

    cudaStream_t st = (cudaStream_t)stream;
    const size_t need = ink2_pf_vm_droute_layout(nullptr, p->max_rows).bytes;
    if (!ink2_pf_reserve_droute(ctx, need, st)) return 0;
    ctx->ink2_vm_max_rows = p->max_rows;
    Ink2PfVmDroutePtrs dr = ink2_pf_vm_droute_layout(ctx->ink2_pf_droute, p->max_rows);

    const int S = p->S, I = t_rt->I, O = 128;
    const long long blocks = (long long)((O + 63) / 64) * ((S + 63) / 64), slots = 4LL * (ctx->sms > 0 ? ctx->sms : 1);
    int ns = 1;
    if (blocks < slots) { long long f = slots / blocks; ns = (int)(f < I / 256 ? f : I / 256); if (ns > 8) ns = 8; if (ns < 1) ns = 1; }
    int kc = ((I + ns - 1) / ns + 15) / 16 * 16;
    ns = (I + kc - 1) / kc;

    ink2_f32t_carve_init(t_rt->device);
    const int gy = (S + 63) / 64;
    float *part = nullptr;
    unsigned *sem_all = ink2_sem_alloc(ctx, (size_t)gy + 129u);
    if (!sem_all) return -1;
    if (ns > 1) {
        part = (float *)hcg_part_buf(ctx, st, (size_t)gy * (size_t)ns * (64u * 128u) * sizeof(float));
        if (!part) return -1;
    }
    Ink2RouterFusedArgs R = {};
    R.x = x; R.w_norm = w_norm; R.r_norm = r_norm; R.rbias = rbias;
    R.w_mt = t_rt->w_bf16_mt;
    R.part = part;
    R.rk_off = (size_t)p->row_ofs * 8u;
    R.weff_w = dr.weff + R.rk_off;
    R.sem_k = sem_all;
    R.sem_win = sem_all + gy;
    R.d_cur_zero = reinterpret_cast<int *>(sem_all + gy + 1);
    R.pos_vm = dr.pos;
    R.cnt_w = cnt_out + (size_t)p->win_idx * 128u;
    R.rscale = p->rscale;
    R.S = S; R.I = I; R.kc = kc; R.ns = ns; R.gy = gy;
    R.disc_x = disc_x;

    const dim3 gd((unsigned)ns, (unsigned)gy, 1u);
    if (norm_x) coli_launch(f32t_bf16_noscr_router_k<true>,  gd, 256, 0, st, R);
    else        coli_launch(f32t_bf16_noscr_router_k<false>, gd, 256, 0, st, R);
    return cuda_ok(cudaGetLastError(), "ink2 pf router fused launch") ? 1 : 0;
}
#else
extern "C" int coli_cuda_ink2_pf_route_win_async(int, const float *, const float *, int *,
                                                 const CcInk2PfRouteWin *, void *) { return 0; }
#endif
