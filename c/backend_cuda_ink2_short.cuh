/* A short prompt can route at most one row per token to each expert.
 * Each expert therefore fits a single 128-row tile along M. Keep the
 * normal grouped tiles and reduction, but build their descriptors on the
 * card from the route's final cursors. The host can collect the histogram
 * while the tiles run. */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__global__ static void ink2_short_tasks_k(Ink2MoETileTask *tasks, const int *ends, const CcExpert *tab,
                                          const __half *xh, __half *hidden, float *parts, CcMoe p) {
    COLI_PDL_WAIT();
    const int e = threadIdx.x;
    const int start = e ? ends[e-1] : 0;
    const uint16_t n = (uint16_t)(ends[e] - start);
    const CcExpert ex = tab[p.t_off + e];
    const float2 sc = p.esc_off ? moe_esc(tab, p, e) : make_float2(0.f, 0.f);
    __half *h = hidden + start * 1152;
    const Ink2MoEShape sh = n <= 32 ? Ink2MoEShape::Rows32 : n <= 64 ? Ink2MoEShape::Rows64 : Ink2MoEShape::Single128;
    tasks[e] = {ex.g, ex.u, xh, h, sc.x, start, n, 18, 1, 2304, 0, 1152, 1, sh, (uint16_t)e, 0, {}};
    tasks[e + 128] = {ex.d, nullptr, h, parts + start * 2304, sc.y, -1, n, 18, 1, 1152, 0, 2304, 1, sh, (uint16_t)e, 0, {}};
}

template<bool GU>
static void ink2_short_tiles(int device, cudaStream_t st, const Ink2MoETileTask *tasks, const int *tok,
                             const CcMoe &p) {
    constexpr int I = GU ? 2304 : 1152, O = GU ? 1152 : 2304;
    constexpr int sm = SM_INK2_MIXED_MT16;
    const dim3 grid(18, 128);
    if ((GU ? p.fmt : p.fmt_d) == 140) {
        ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<GU, false, true, 1>, sm,
                            GU ? &g_ink2_nv_gu_v1 : &g_ink2_nv_dn_v1, device);
        coli_launch((ink2_nvfp4_mixed_mt16_k<GU, false, true, 1>), grid, 256, sm, st,
                    tasks, (const int *)nullptr, 128, tok, (const float *)nullptr, I, O, p.act_a, p.act_b, 0, 0u);
    } else {
        ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<GU, true, true>, sm,
                            GU ? &g_ink2_q8_gu_rows_v1 : &g_ink2_q8_dn_rows_v1, device);
        coli_launch((ink2_q8_mixed_mt16_k<GU, true, true>), grid, 256, sm, st,
                    tasks, (const int *)nullptr, 128, tok, I, O, p.act_a, p.act_b, 0);
    }
}

/* Called immediately after ink2_pf_route_dev on this stream. No work has
 * been submitted here when returning -1, so a host plan is still safe. */
extern "C" int coli_cuda_ink2_short_moe_async(int device, const CcExpert *tab, const float *x, float *y,
                                               const CcMoe *p, void *stream) {
    if (fault_injected()) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || !tab || ctx->ink2_shared_tab != tab || !ctx->ink2_repacked || !x || !y || !p ||
        p->S <= CC_MOE_FRAME_ROWS || p->S > 128 || p->D != 2304 || p->I != 1152 || p->E != 128 || p->K != 8 ||
        p->act != 1 || p->t_off < 0 || p->t_off > 23 * 128 || p->t_off % 128 ||
        (p->fmt != 140 && p->fmt != 108) || (p->fmt_d != 140 && p->fmt_d != 108) ||
        !ink2_prefill_moe_cpasync_on() || !ctx->ink2_pf_droute ||
        ctx->ink2_pf_droute_cap < ink2_pf_droute_layout(nullptr, p->S).bytes) return -1;
    if (!select_ctx(ctx)) return 0;
    const cudaStream_t st = (cudaStream_t)stream;
    const Ink2PfDroutePtrs dr = ink2_pf_droute_layout(ctx->ink2_pf_droute, p->S);
    const size_t total = (size_t)p->S * 8;
    const size_t hb = total * 1152 * sizeof(__half), yb = total * 2304 * sizeof(float);
    if (!ink2_pf_l2_reserve_and_bind(ctx, st, hb + yb + 256 * sizeof(Ink2MoETileTask))) return -1;
    char *arena = static_cast<char *>(ctx->ink2_pf_l2_arena);
    __half *h = reinterpret_cast<__half *>(arena);
    __half *xh = reinterpret_cast<__half *>(arena + hb);
    float *out = reinterpret_cast<float *>(arena + hb);  /* xh dies after gate/up */
    auto *tasks = reinterpret_cast<Ink2MoETileTask *>(arena + hb + yb);
    const long long nx4 = (long long)p->S * (2304 / 4);
    coli_launch(ink2_short_tasks_k, 1, 128, 0, st, tasks, dr.cur, tab, xh, h, out, *p);
    coli_launch(hcm_half_k, (unsigned)((nx4 + 255) / 256), 256, 0, st,
                reinterpret_cast<const float4 *>(x), reinterpret_cast<uint2 *>(xh), nx4);
    ink2_short_tiles<true>(device, st, tasks, dr.tok, *p);
    ink2_short_tiles<false>(device, st, tasks + 128, dr.tok, *p);
    coli_launch((ink2_pf_scatter_sum_slice_k<true, 2304>), (unsigned)p->S, 256, 0, st,
                y, out, dr.pos, dr.weff, p->S, 8, 2304, 0);
    const size_t lines = hb / 128;
    coli_launch(ink2_discard_l2_lines_k, (unsigned)((lines + 255) / 256), 256, 0, st, arena, lines);
    if (ink2_prefill_super_batch_on()) ink2_pf_l2_unbind(ctx, st);
    return cuda_ok(cudaGetLastError(), "ink2 short prompt experts") ? 1 : 0;
}
#endif
