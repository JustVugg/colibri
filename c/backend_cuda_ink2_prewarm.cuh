/* backend_cuda_ink2_prewarm.cuh -- the warm-up at start, included last by backend_cuda.cu: it asks for the
 * attributes of the kernels of the other backend_cuda_ink2_*.cuh files and sets up their scratch, so that a
 * prompt's first layer pays for none of it. */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* Bind only after the owner checked every table entry. A mixed layout,
 * a host staging pool and the legacy decoder keep their own readers. */
extern "C" int coli_cuda_ink2_shared_table(int device, const void *table) {
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    if (table && (ctx->ink2_shared_tab || ctx->ink2_repacked || ctx->ink2_decode_fast ||
                  ctx->moe_stage || !hcg_ok(ctx) || !bd_nvfp4_fast_on(true))) return 0;
    if (table) {
        /* PTX built below sm_80 has no HMMA tile body, even if the driver
         * later compiles it on a newer device. */
        cudaFuncAttributes attr = {};
        if (cudaFuncGetAttributes(&attr, ink2_nvfp4_mixed_mt16_k<true, false, true, 1>) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        if (attr.binaryVersion < 80 || (attr.ptxVersion && attr.ptxVersion < 80)) return 0;
    }
    ctx->ink2_shared_tab = table;
    ctx->ink2_shared_q8 = 0;
    if (table && ink2_sw_on(std::getenv("COLI_CUDA_INK2_DECODE")) && ink2_moe_cp_on() &&
        ink2_dec_xq_buf(ctx, 32768u, nullptr)) {
        ink2_moe_cp_carve_init(device, ctx->device_profile == Q36_GPU_L4);
        ctx->ink2_shared_q8 = 1;
    }
    return 1;
}
#endif

extern "C" int coli_cuda_ink2_pf_prewarm(int device, int warm_rows, int K, int D, int I, int E, void *stream) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)device; (void)warm_rows; (void)K; (void)D; (void)I; (void)E; (void)stream; return 1;
#else
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    (void)bd_table(ctx);
    (void)ink2_sem_alloc(ctx, 1024);
    cudaStream_t st = (cudaStream_t)stream;
    cudaFuncAttributes fa;
    const void *fns[] = {
        (const void *)hcm_half_k, (const void *)hcm_half_3_k, (const void *)hcm_sum_k,
        (const void *)hcm_dense_k<8, 64, 128, false>,
        (const void *)hcm_dense_k<8, 128, 128, false>,
        (const void *)hcm_dense_k<8, 256, 128, false>,
        (const void *)hcm_dense_q8_l2sk_k<64, false>,  (const void *)hcm_dense_q8_l2sk_k<64, true>,
        (const void *)hcm_dense_q8_l2sk_k<128, false>, (const void *)hcm_dense_q8_l2sk_k<128, true>,
        (const void *)hcm_dense_q8_l2sk_k<256, false>, (const void *)hcm_dense_q8_l2sk_k<256, true>,
        (const void *)hcm_dense_q8_5mat_k<64, false>,  (const void *)hcm_dense_q8_5mat_k<64, true>,
        (const void *)hcm_dense_q8_5mat_k<128, false>, (const void *)hcm_dense_q8_5mat_k<128, true>,
        (const void *)hcm_dense_q8_5mat_k<256, false>, (const void *)hcm_dense_q8_5mat_k<256, true>,
        (const void *)ink2_rms_hm_k,
        (const void *)f32t_gemm_lg_down_scaled_k<32>,
        (const void *)f32t_loopgate_pf_32_k,
        (const void *)f32t_gemm_ink2_k<32, 32, 6>,
        (const void *)f32t_gemm_ink2_k<32, 64, 5>,
        (const void *)f32t_bf16_noscr_k<32, 32, 6>,
        (const void *)f32t_bf16_noscr_k<32, 64, 5>,
        (const void *)f32t_bf16_noscr_k<64, 64, 3>,
        (const void *)f32t_bf16_noscr_mt_k<32, 32, 6, false>,
        (const void *)f32t_bf16_noscr_mt_k<32, 64, 5, false>,
        (const void *)f32t_bf16_noscr_mt_k<64, 64, 3, false>,
        (const void *)f32t_bf16_noscr_mt_k<32, 32, 6, true>,
        (const void *)f32t_bf16_noscr_mt_k<32, 64, 5, true>,
        (const void *)f32t_bf16_noscr_mt_k<64, 64, 3, true>,
        (const void *)f32t_bf16_noscr_mt_k<32, 32, 6, false, true>,
        (const void *)f32t_bf16_noscr_mt_k<32, 64, 5, false, true>,
        (const void *)f32t_bf16_noscr_mt_k<64, 64, 3, false, true>,
        (const void *)f32t_bf16_noscr_mt_k<32, 32, 6, true,  true>,
        (const void *)f32t_bf16_noscr_mt_k<32, 64, 5, true,  true>,
        (const void *)f32t_bf16_noscr_mt_k<64, 64, 3, true,  true>,
        (const void *)f32t_bf16_noscr_mt_3g_k<false>,
        (const void *)f32t_bf16_noscr_mt_3g_k<true>,
        (const void *)f32t_lg_down_prep_bf16_k,
        (const void *)f32t_lg_down_prep_bf16_mt_k<false>,
        (const void *)f32t_lg_down_prep_bf16_mt_k<true>,
        (const void *)f32t_loopgate_prep_32_bf16_k,
        (const void *)f32t_loopgate_prep_32_bf16_mt_k<false>,
        (const void *)f32t_loopgate_prep_32_bf16_mt_k<true>,
        (const void *)bd_gemv_i8_k<8, 1, false, false>,
        (const void *)bd_gemv_i8_k<8, 1, true, false>,
        (const void *)bd_gemv_i8_k<8, 4, false, false>,
        (const void *)bd_gemv_i8_k<8, 4, true, true>,
        (const void *)bd_mmg_k<8, 1, 16, 4>,
        (const void *)bdx_quant_k,
        (const void *)f32_gemv_k, (const void *)f32_few_k, (const void *)quant_matmul, (const void *)f32t_gemm_k,
        (const void *)f32_gemv_ink2_k<2304, float>, (const void *)f32_gemv_ink2_k<2304, uint16_t>,
        (const void *)f32_gemv_ink2_k<4608, float>, (const void *)f32_gemv_ink2_k<0, float>,
        (const void *)bd_gemv_q8_quant_s1_k, (const void *)moe_bd_quant_s1_k,
        (const void *)bd_gemv_q8_tile16_s1_k, (const void *)bd_gemv_q8_5mat_tile16_s1_k,
        (const void *)bd_gemv_q8_s1_k<16, false>, (const void *)bd_gemv_q8_s1_k<16, true>,
        (const void *)bd_gemv_q8_5mat_s1_k<16, false>, (const void *)bd_gemv_q8_5mat_s1_k<16, true>,
        (const void *)moe_bd_gu_s1_cp_k<40, false>, (const void *)moe_bd_gu_s1_cp_k<8, false>,
        (const void *)moe_bd_dn_s1_cp_k<40, 3>, (const void *)moe_bd_dn_s1_cp_k<8, 2>,
        (const void *)moe_bd_gu_s1_k<40, 16>, (const void *)moe_bd_dn_s1_k<40, 8>,
        (const void *)moe_bd_gu_s1_k<8, 16>,  (const void *)moe_bd_dn_s1_k<8, 8>,
        (const void *)moe_bd_gu_k<40>, (const void *)moe_bd_dn_k<40>,
        (const void *)moe_bd_gu_k<8>, (const void *)moe_bd_dn_k<8>, (const void *)moe_sum_k,
        (const void *)ink2_pf_gather_k<false, false>, (const void *)ink2_pf_gather_k<true, false>,
        (const void *)ink2_pf_gather_k<false, true>,  (const void *)ink2_pf_gather_k<true, true>,
        (const void *)bd_gemv_nvfp4_grp_s1_k, (const void *)bd_gemv_nvfp4_grp_gu_s1_k,
        (const void *)bd_gemv_nvfp4_grp_sm_k<2, false>,  (const void *)bd_gemv_nvfp4_grp_sm_k<2, true>,
        (const void *)bd_gemv_nvfp4_grp_sm_k<4, false>,  (const void *)bd_gemv_nvfp4_grp_gu_z_k<4, 4, 4>,
        (const void *)bd_gemv_nvfp4_grp_gu_z_k<8, 2, 3>, (const void *)bd_gemv_nvfp4_grp_gu_z_k<15, 3, 2>,
        (const void *)bd_gemv_nvfp4_grp_sm_k<8, false>, (const void *)bd_gemv_nvfp4_grp_sm_k<15, false>,
        (const void *)bd_gemv_i8_grp_q8_k<1, false>,  (const void *)bd_gemv_i8_grp_q8_k<1, true>,
        (const void *)bd_gemv_i8_grp_q8_k<4, false>,  (const void *)bd_gemv_i8_grp_q8_k<4, true>,
        (const void *)bd_gemv_i8_grp_q8_k<8, false>,  (const void *)bd_gemv_i8_grp_q8_k<8, true>,
        (const void *)bd_gemv_i8_grp_q8_k<15, false>, (const void *)bd_gemv_i8_grp_q8_k<15, true>,
        (const void *)hcm_nvfp4_grp_coal_k<64, 128, true>,  (const void *)hcm_nvfp4_grp_coal_k<64, 128, false>,
        (const void *)hcm_nvfp4_grp_coal_k<128, 64, true>,  (const void *)hcm_nvfp4_grp_coal_k<128, 64, false>,
        (const void *)hcm_nvfp4_grp_coal_ns1_128_k<true>,   (const void *)hcm_nvfp4_grp_coal_ns1_128_k<false>,
        (const void *)hcm_q8_grp_noscr_k<64, 128, true>,    (const void *)hcm_q8_grp_noscr_k<64, 128, false>,
        (const void *)hcm_q8_grp_noscr_k<128, 64, true>,    (const void *)hcm_q8_grp_noscr_k<128, 64, false>,
        (const void *)hcm_grp_ns1_glu_k<8, 128>,            (const void *)hcm_grp_ns1_glu_k<8, 256>,
        (const void *)hcg_grp_noscr_k<240>, (const void *)hcg2_grp_noscr_k<240>,
        (const void *)hcg_grp_k<240>, (const void *)hcg2_grp_k<240>,
        (const void *)hcm_grp_noscr_k<40, 64, 128>,
        (const void *)hcm_grp_k<40, 64, 128>, (const void *)hcm_grp_k<40, 128, 128>,
        (const void *)hcm_grp_noscr_k<8, 64, 128>,
        (const void *)hcm_grp_k<8, 64, 128>, (const void *)hcm_grp_k<8, 128, 128>, (const void *)hcm_grp_k<8, 256, 128>,
        (const void *)hcm_sum_grp_k,
        (const void *)ink2_pf_act_k, (const void *)ink2_pf_act_mixed_1152_k, (const void *)ink2_pf_act_mixed_k,
        (const void *)ink2_pf_scatter_sum_k<false>, (const void *)ink2_pf_scatter_sum_k<true>,
        (const void *)ink2_vm_scatter_sum_2304_k<false>, (const void *)ink2_vm_scatter_sum_2304_k<true>,
        (const void *)ink2_pf_route_128_k, (const void *)ink2_pf_cnt_ofs_k, (const void *)ink2_pf_place_k,
        (const void *)ink2_pf_cnt_zero_k,
        (const void *)ink2_pf_place_rel_k, (const void *)ink2_pf_remap_super_k,
        (const void *)ink2_discard_l2_lines_k, (const void *)ink2_repack_nvfp4_16x128_k, (const void *)ink2_repack_q8_16x128_k,
        (const void *)ink2_nvfp4_simt8_gu_k<true>, (const void *)ink2_nvfp4_simt8_gu_k<false>, (const void *)ink2_nvfp4_simt8_dn_k,
        (const void *)ink2_q8_simt8_gu_k, (const void *)ink2_q8_simt8_dn_k,
        (const void *)ink2_nvfp4_mixed_mt16_k<true, true, false>,  (const void *)ink2_nvfp4_mixed_mt16_k<true, false, false>,
        (const void *)ink2_nvfp4_mixed_mt16_k<false, false, false>,
        (const void *)ink2_nvfp4_mixed_mt16_k<true, false, true, 0>, (const void *)ink2_nvfp4_mixed_mt16_k<false, false, true, 0>,
        (const void *)ink2_nvfp4_mixed_mt16_k<true, false, true, 1>, (const void *)ink2_nvfp4_mixed_mt16_k<false, false, true, 1>,
        (const void *)ink2_q8_mixed_mt16_k<true, false>, (const void *)ink2_q8_mixed_mt16_k<false, false>,
        (const void *)ink2_q8_mixed_mt16_k<true, true, false>, (const void *)ink2_q8_mixed_mt16_k<false, true, false>,
        (const void *)ink2_q8_mixed_mt16_k<true, true, true>,  (const void *)ink2_q8_mixed_mt16_k<false, true, true>,
        (const void *)f32t_lg_down_3g_k<false>,           (const void *)f32t_lg_down_3g_k<true>,
        (const void *)ink2_pf_scatter_sum_slice_k<true, 2304>, (const void *)ink2_pf_scatter_sum_slice_k<false, 2304>,
        (const void *)ink2_pf_scatter_sum_slice_k<true, 1152>, (const void *)ink2_pf_scatter_sum_slice_k<false, 1152>,
        (const void *)ink2_pf_scatter_sum_slice_k<true, 768>,  (const void *)ink2_pf_scatter_sum_slice_k<false, 768>,
        (const void *)ink2_pf_scatter_sum_slice_k<true, 384>,  (const void *)ink2_pf_scatter_sum_slice_k<false, 384>,
        (const void *)ink2_pf_scatter_sum_slice_k<true, 256>,  (const void *)ink2_pf_scatter_sum_slice_k<false, 256>,
        (const void *)ink2_pf_scatter_sum_slice_k<true, 128>,  (const void *)ink2_pf_scatter_sum_slice_k<false, 128>,
    };
    for (size_t k = 0; k < sizeof fns / sizeof fns[0]; k++) (void)cudaFuncGetAttributes(&fa, fns[k]);
    ink2_moe_cp_carve_init(device, ctx->device_profile == Q36_GPU_L4);
    ink2_f32t_carve_init(device);
    ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<64, false>,  HcmTile<64, 128>::SMEM,  &g_ink2_q8_5mat_64,  device);
    ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<128, false>, HcmTile<128, 128>::SMEM, &g_ink2_q8_5mat_128, device);
    ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<256, false>, HcmTile<256, 128>::SMEM, &g_ink2_q8_5mat_256, device);
    ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<64, true>,   HcmTile<64, 128>::SMEM,  &g_ink2_q8_5mat_p16_64,  device);
    ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<128, true>,  HcmTile<128, 128>::SMEM, &g_ink2_q8_5mat_p16_128, device);
    ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<256, true>,  HcmTile<256, 128>::SMEM, &g_ink2_q8_5mat_p16_256, device);
    constexpr int SM_NVC64     = 3 * (64 * HCM_BK * 2)  + 2 * (128 * HCM_BK * 2) + 2 * (128 * 18 * 4);
    constexpr int SM_NVC128    = 3 * (128 * HCM_BK * 2) + 2 * (64 * HCM_BK * 2)  + 2 * (64 * 18 * 4);
    constexpr int SM_NVC128_N1 = 2 * (128 * HCM_BK * 2) + 2 * (128 * HCM_BK * 2) + 2 * (128 * 9 * 4);
    ink2_set_smem_carve((const void *)bd_gemv_nvfp4_grp_sm_k<8, false>,   8 * 128 * 16,  &g_ink2_nv8, device);
    ink2_set_smem_carve((const void *)bd_gemv_nvfp4_grp_sm_k<15, false>,  15 * 128 * 16, &g_ink2_nv15, device);
    ink2_set_smem_carve((const void *)bd_gemv_nvfp4_grp_gu_z_k<8, 2, 3>,  8 * 128 * 16,  &g_ink2_nvz8_gu, device);
    ink2_set_smem_carve((const void *)bd_gemv_nvfp4_grp_gu_z_k<15, 3, 2>, 15 * 128 * 16, &g_ink2_nvz15_gu, device);
    ink2_set_smem_carve((const void *)bd_gemv_i8_grp_q8_k<8, false>,  D > 0 ? (int)bd_xq_q8_bytes(D, 8)  : 24 * 1024, &g_ink2_q8_8, device);
    ink2_set_smem_carve((const void *)bd_gemv_i8_grp_q8_k<15, false>, D > 0 ? (int)bd_xq_q8_bytes(D, 15) : 44 * 1024, &g_ink2_q8_15, device);
    ink2_set_smem_carve((const void *)bd_gemv_i8_grp_q8_k<8, true>,   D > 0 ? (int)bd_xq_q8_bytes(D, 8)  : 24 * 1024, &g_ink2_q8_8_u, device);
    ink2_set_smem_carve((const void *)bd_gemv_i8_grp_q8_k<15, true>,  D > 0 ? (int)bd_xq_q8_bytes(D, 15) : 44 * 1024, &g_ink2_q8_15_u, device);
    if (ctx->device_profile == Q36_GPU_L4 && D == 2304 && I == 1152) {
        ink2_set_smem_carve((const void *)ink2_pf_gu15_situ_k, 15 * 128 * 16, &g_ink2_gu15_situ, device);
        ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_k<true>,  SM_NVC64, &g_ink2_mixed_gu, device);
        ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_k<false>, SM_NVC64, &g_ink2_mixed_dn, device);
    }
    if (ctx->compute_major >= 8 && D == 2304 && I == 1152) {
        ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, true>,   SM_INK2_MIXED_MT16, &g_ink2_nv_gu_xs, device);
        ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, false>,  SM_INK2_MIXED_MT16, &g_ink2_nv_gu_nx, device);
        ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<false, false>, SM_INK2_MIXED_MT16, &g_ink2_nv_dn,    device);
        ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<true>,            SM_INK2_MIXED_MT16, &g_ink2_q8_gu,    device);
        ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<false>,           SM_INK2_MIXED_MT16, &g_ink2_q8_dn,    device);
    }
    ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_k<64, 128, true>,  SM_NVC64,     &g_ink2_nvc64_g, device);
    ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_k<64, 128, false>, SM_NVC64,     &g_ink2_nvc64_d, device);
    ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_k<128, 64, true>,  SM_NVC128,    &g_ink2_nvc128_64_g, device);
    ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_k<128, 64, false>, SM_NVC128,    &g_ink2_nvc128_64_d, device);
    ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_ns1_128_k<true>,   SM_NVC128_N1, &g_ink2_nvc128_ns1_g, device);
    ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_ns1_128_k<false>,  SM_NVC128_N1, &g_ink2_nvc128_ns1_d, device);
    ink2_set_smem_carve((const void *)hcm_q8_grp_noscr_k<64, 128, true>,    Ink2HcmTile<64, 128>::SMEM,  &g_ink2_q8ns64_g, device);
    ink2_set_smem_carve((const void *)hcm_q8_grp_noscr_k<64, 128, false>,   Ink2HcmTile<64, 128>::SMEM,  &g_ink2_q8ns64_d, device);
    ink2_set_smem_carve((const void *)hcm_q8_grp_noscr_k<128, 64, true>,    Ink2HcmTile<128, 64>::SMEM,  &g_ink2_q8ns128_g, device);
    ink2_set_smem_carve((const void *)hcm_q8_grp_noscr_k<128, 64, false>,   Ink2HcmTile<128, 64>::SMEM,  &g_ink2_q8ns128_d, device);
    ink2_set_smem_carve((const void *)hcm_grp_ns1_glu_k<8, 128>,            Ink2HcmTile<128, 128>::SMEM, &g_ink2_q8ns1_128, device);
    ink2_set_smem_carve((const void *)hcm_grp_ns1_glu_k<8, 256>,            Ink2HcmTile<256, 128>::SMEM, &g_ink2_q8ns1_256, device);
    ink2_set_smem_carve((const void *)hcm_grp_noscr_k<40, 64, 128>, HcmTile<64, 128>::SMEM,  &g_ink2_nvhcm64_ns, device);
    ink2_set_smem_carve((const void *)hcm_grp_k<40, 64, 128>,       HcmTile<64, 128>::SMEM,  &g_ink2_nvhcm64, device);
    ink2_set_smem_carve((const void *)hcm_grp_k<40, 128, 128>,      HcmTile<128, 128>::SMEM, &g_ink2_nvhcm128, device);
    ink2_set_smem_carve((const void *)hcm_grp_noscr_k<8, 64, 128>,  HcmTile<64, 128>::SMEM,  &g_ink2_hcm64_ns, device);
    ink2_set_smem_carve((const void *)hcm_grp_k<8, 64, 128>,        HcmTile<64, 128>::SMEM,  &g_ink2_hcm64, device);
    ink2_set_smem_carve((const void *)hcm_grp_k<8, 128, 128>,       HcmTile<128, 128>::SMEM, &g_ink2_hcm128, device);
    ink2_set_smem_carve((const void *)hcm_grp_k<8, 256, 128>,       HcmTile<256, 128>::SMEM, &g_ink2_hcm256, device);
    if (!ctx->ink2_pf_ev) (void)cudaEventCreateWithFlags(&ctx->ink2_pf_ev, cudaEventDisableTiming);
    if (!ctx->ink2_pf_ev2) (void)cudaEventCreateWithFlags(&ctx->ink2_pf_ev2, cudaEventDisableTiming);
    if (warm_rows > 0 && K > 0 && D > 0 && I > 0) {
        if (ctx->compute_major >= 8 && D == 2304 && I == 1152 && ink2_prefill_moe_tiles_on()) {
            /* a 48 MiB arena kept in L2 takes the place of ink2_pf_x and ink2_pf_g (108 MiB) and is never reallocated;
             * only reserved here: the L2 access window is set at the MoE's phase B, not before */
            if (ink2_prefill_super_batch_on()) (void)ink2_pf_l2_reserve(ctx, st, 48u << 20);
            else                   (void)ink2_pf_l2_reserve_and_bind(ctx, st, 48u << 20);
        } else {
            const size_t tot = (size_t)warm_rows * (size_t)K;
            (void)ink2_pf_reserve_dev(&ctx->ink2_pf_x, &ctx->ink2_pf_x_cap, tot * (size_t)D * sizeof(float), st);
            (void)ink2_pf_reserve_dev(&ctx->ink2_pf_g, &ctx->ink2_pf_g_cap, tot * (size_t)I * sizeof(float), st);
        }
        /* the fused GLU paths need no ink2_pf_u (36 MiB): only the fallback allocates it, when it runs */
        const size_t mcap_warm = ink2_prefill_super_batch_on() ? (1u << 20) : (256u << 10);
        (void)ink2_pf_reserve_meta(ctx, mcap_warm, st);
        if (ink2_prefill_super_batch_on())
            (void)ink2_pf_reserve_meta_slot(&ctx->ink2_pf_dmeta2, &ctx->ink2_pf_hmeta2, &ctx->ink2_pf_meta_cap2, mcap_warm, st);
        (void)ink2_pf_reserve_droute(ctx, ink2_pf_droute_layout(nullptr, warm_rows).bytes, st);
    }
    /* COLI_CUDA_INK2_PERSIST_SCR=0: the dense GEMMs do not keep this partials buffer for the whole run;
     * COLI_CUDA_INK2_DECODE=0: the one-row decode without its fast paths (Q8 rows quantized once, cp.async MoE) */
    if (hcg_part_buf(ctx, st, 32u << 20)) {
        const char *ep = std::getenv("COLI_CUDA_INK2_PERSIST_SCR");
        ctx->ink2_persist_scr = !(ep && *ep == '0');
    }
    if (!ctx->ink2_shared_tab && ink2_dec_xq_buf(ctx, 32768u, st)) {
        const char *ed = std::getenv("COLI_CUDA_INK2_DECODE");
        ctx->ink2_decode_fast = !(ed && *ed == '0');
    }
    (void)bd_xq_scratch(st, 1u << 20);
    (void)E;
    (void)cudaGetLastError();
    return 1;
#endif
}
