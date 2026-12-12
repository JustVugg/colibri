/* cuda_ink2c_prewarm.cuh -- the warm-up at start, included last by cuda_inkc.cuh: it asks for the attributes
 * of the chain's kernels and has the backend do the same for its own (coli_cuda_ink2_pf_prewarm), so that the
 * first prompt pays for none of it. */

extern "C" int coli_cuda_ink2_pf_prewarm(int device, int warm_rows, int K, int D, int I, int E, void *stream);

static int cc_ink2_prewarm(int warm_rows, int K, int D, int I, int E, int H, int hd, int max_t) {
    CcCtx *c = live();
    if (!c) return 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    cudaFuncAttributes fa;
    const void *fns[] = {
        (const void *)cc_norm_k<8>, (const void *)cc_norm_k<12>, (const void *)cc_norm_k<16>, (const void *)cc_norm_k<0>,
        (const void *)cc_ew_k, (const void *)cc_route_k,
        (const void *)cc_copy_k, (const void *)cc_regions_k, (const void *)cc_copy_grid_k,
        (const void *)ccg_sconv_k, (const void *)ccg_relattn_k<float>, (const void *)ccg_relattn_k<__half>, (const void *)ccg_relattn_join_k,
        (const void *)ccg_relattn_pf_k<4, float>,  (const void *)ccg_relattn_pf_k<8, float>,  (const void *)ccg_relattn_pf_k<16, float>,
        (const void *)ccg_relattn_pf_k<4, __half>, (const void *)ccg_relattn_pf_k<8, __half>, (const void *)ccg_relattn_pf_k<16, __half>,
        (const void *)ccg_relattn_pf_glob_long_k<false, float>,  (const void *)ccg_relattn_pf_glob_long_k<true, float>,
        (const void *)ccg_relattn_pf_glob_long_k<false, __half>,
        (const void *)ccg_relattn_pf_glob_h_k<false>, (const void *)ccg_relattn_pf_glob_h_k<true>,
        (const void *)ccg_relattn_pf_slid_h_k<false>, (const void *)ccg_relattn_pf_slid_h_k<true>,
        (const void *)ccg_ink2_f32_to_f16_k,
        (const void *)ccg_relattn_pf_glob_k<false, false, float>,  (const void *)ccg_relattn_pf_glob_k<true, false, float>,
        (const void *)ccg_relattn_pf_glob_k<false, true,  float>,  (const void *)ccg_relattn_pf_glob_k<true, true,  float>,
        (const void *)ccg_relattn_pf_glob_k<false, false, __half>, (const void *)ccg_relattn_pf_glob_k<true, false, __half>,
        (const void *)ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, false, false, float>,
        (const void *)ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, true,  false, float>,
        (const void *)ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, false, true,  float>,
        (const void *)ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, true,  true,  float>,
        (const void *)ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, false, false, __half>,
        (const void *)ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, true,  false, __half>,
        (const void *)ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  false, false, float>,
        (const void *)ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  true,  false, float>,
        (const void *)ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  false, true,  float>,
        (const void *)ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  true,  true,  float>,
        (const void *)ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  false, false, __half>,
        (const void *)ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  true,  false, __half>,
        (const void *)ccg_relattn_dec_gqa3_k<float>,    (const void *)ccg_relattn_dec_gqa3_k<__half>,
        (const void *)ccg_relattn_dec_gqa3_slab_k<float>, (const void *)ccg_relattn_dec_gqa3_slab_k<__half>,
        (const void *)ccg_relattn_dec_gqa3_slab_pre_k,
        (const void *)ccg_relattn_head_s1_k<false, false>, (const void *)ccg_relattn_head_s1_k<false, true>,
        (const void *)ccg_relattn_head_s1_k<true, true>,
        (const void *)ccg_relattn_head_s1_b_k<false, false>, (const void *)ccg_relattn_head_s1_b_k<false, true>,
        (const void *)ccg_relattn_head_s1_b_k<true, true>,
        (const void *)ccg_relattn_join_warp_k,
        (const void *)ccg_relattn_dec1_gqa3_k<false, float>,  (const void *)ccg_relattn_dec1_gqa3_k<true, float>,
        (const void *)ccg_relattn_dec1_gqa3_k<false, __half>, (const void *)ccg_relattn_dec1_gqa3_k<true, __half>,
        (const void *)ccg_ink2_mix_k,
        (const void *)ccg_ink2_clip_k, (const void *)ccg_ink2_dconv_k,
        (const void *)ccg_ink2_loopgate_f32_k<float>, (const void *)ccg_ink2_loopgate_f32_k<uint16_t>,
        (const void *)ccg_sconv_fused_k,
        (const void *)ccg_sconv_pf_k, (const void *)ccg_sconv_pf_ring_k, (const void *)ccg_ink2_dconv_pf_k,
        (const void *)ccg_ink2_kv_scatter_k<float>, (const void *)ccg_ink2_kv_scatter_k<__half>,
        (const void *)ccg_sconv_fused_kvs_k,
        (const void *)ink2_norm_gate_down3_s1_k<false, uint16_t>, (const void *)ink2_norm_gate_down3_s1_k<false, float>,
        (const void *)ccg_ink2_loopgate3_f32_k<uint16_t>, (const void *)ccg_ink2_loopgate3_f32_k<float>,
        (const void *)ccg_ink2_mix_2304_evict_pair_k<1, 1>, (const void *)ccg_ink2_mix_2304_evict_pair_k<1, 2>,
        (const void *)ccg_ink2_mix_2304_evict_pair_k<1, 3>, (const void *)ccg_ink2_mix_2304_evict_pair_k<1, 4>,
        (const void *)ccg_ink2_mix_2304_evict_pair_k<2, 1>, (const void *)ccg_ink2_mix_2304_evict_pair_k<2, 2>,
        (const void *)ccg_ink2_mix_2304_evict_pair_k<2, 3>, (const void *)ccg_ink2_mix_2304_evict_pair_k<2, 4>,
        (const void *)ccg_ink2_mix_2304_evict_pair_k<3, 1>, (const void *)ccg_ink2_mix_2304_evict_pair_k<3, 2>,
        (const void *)ccg_ink2_mix_2304_evict_pair_k<3, 3>, (const void *)ccg_ink2_mix_2304_evict_pair_k<3, 4>,
        (const void *)ccg_ink2_mix_2304_evict_pair_k<4, 1>, (const void *)ccg_ink2_mix_2304_evict_pair_k<4, 2>,
        (const void *)ccg_ink2_mix_2304_evict_pair_k<4, 3>, (const void *)ccg_ink2_mix_2304_evict_pair_k<4, 4>,
        (const void *)ccg_ink2_kv_conv_qkrv_sink_s1_k<true, 0, uint16_t>, (const void *)ccg_ink2_kv_conv_qkrv_sink_s1_k<false, 4, uint16_t>,
        (const void *)ccg_ink2_kv_conv_qkrv_sink_s1_k<false, 0, uint16_t>, (const void *)ccg_ink2_kv_conv_qkrv_sink_s1_k<true, 0, float>,
        (const void *)ccg_ink2_kv_conv_qkrv_sink_s1_k<false, 4, float>, (const void *)ccg_ink2_kv_conv_qkrv_sink_s1_k<false, 0, float>,
        (const void *)ccg_ink2_f32_gemv_pair_k<uint16_t>, (const void *)ccg_ink2_f32_gemv_pair_k<float>,
        (const void *)ccg_ink2_norm_multi_k<false, false>, (const void *)ccg_ink2_norm_multi_k<false, true>,
        (const void *)ccg_ink2_norm_multi_k<true, false>,
        (const void *)ccg_ink2_qkrv_prep_k,
        (const void *)ccg_ink2_mix_2304_k<1, false, false>, (const void *)ccg_ink2_mix_2304_k<2, false, false>,
        (const void *)ccg_ink2_mix_2304_k<3, false, false>, (const void *)ccg_ink2_mix_2304_k<4, false, false>,
        (const void *)ccg_ink2_mix_2304_k<1, false, false, true>, (const void *)ccg_ink2_mix_2304_k<2, false, false, true>,
        (const void *)ccg_ink2_mix_2304_k<3, false, false, true>, (const void *)ccg_ink2_mix_2304_k<4, false, false, true>,
        (const void *)ccg_ink2_mix_2304_k<1, true, false>,  (const void *)ccg_ink2_mix_2304_k<2, true, false>,
        (const void *)ccg_ink2_mix_2304_k<3, true, false>,  (const void *)ccg_ink2_mix_2304_k<4, true, false>,
        (const void *)ccg_ink2_mix_2304_k<1, true, true>,   (const void *)ccg_ink2_mix_2304_k<2, true, true>,
        (const void *)ccg_ink2_mix_2304_k<3, true, true>,   (const void *)ccg_ink2_mix_2304_k<4, true, true>,
        (const void *)ccg_ink2_mix_multi_k<3, 2>, (const void *)ccg_ink2_mix_multi_k<3, 5>, (const void *)ccg_ink2_mix_multi_k<3, 10>,
        (const void *)ccg_ink2_mix_multi_k<4, 2>, (const void *)ccg_ink2_mix_multi_k<4, 5>, (const void *)ccg_ink2_mix_multi_k<4, 10>,
        (const void *)ccg_ink2_mix_multi3_norm_k<1, false>, (const void *)ccg_ink2_mix_multi3_norm_k<2, false>,
        (const void *)ccg_ink2_mix_multi3_norm_k<3, false>, (const void *)ccg_ink2_mix_multi3_norm_k<4, false>,
        (const void *)ccg_ink2_mix_multi3_norm_k<1, true>,  (const void *)ccg_ink2_mix_multi3_norm_k<2, true>,
        (const void *)ccg_ink2_mix_multi3_norm_k<3, true>,  (const void *)ccg_ink2_mix_multi3_norm_k<4, true>,
        (const void *)ccg_ink2_embd_q8_k, (const void *)ccg_ink2_embd_q8_fast_k, (const void *)ccg_ink2_loop_prep_pf_k,
        (const void *)ccg_sconv_pf_1l_k<>, (const void *)ccg_sconv_pf_1l_k<4>,
        (const void *)ccg_ink2_kv_sconv_prep_pf_k<0, float>,  (const void *)ccg_ink2_kv_sconv_prep_pf_k<4, float>,
        (const void *)ccg_ink2_kv_sconv_prep_pf_k<0, __half>, (const void *)ccg_ink2_kv_sconv_prep_pf_k<4, __half>,
        (const void *)ccg_ink2_kv_dconv_prep_pf_k<0, float>,  (const void *)ccg_ink2_kv_dconv_prep_pf_k<4, float>,
        (const void *)ccg_ink2_kv_dconv_prep_pf_k<0, __half>, (const void *)ccg_ink2_kv_dconv_prep_pf_k<4, __half>,
        (const void *)ccg_ink2_kv_sconv_prep_w4_k, (const void *)ccg_ink2_kv_dconv_prep_w4_k,
        (const void *)ccg_ink2_kv_sconv_prep_w4u_k, (const void *)ccg_ink2_kv_dconv_prep_w4u_k,
        (const void *)ccg_ink2_qr_clip_pf_k,
        (const void *)ccg_ink2_kv_ring_merge_k<float>, (const void *)ccg_ink2_kv_ring_merge_k<__half>,
        (const void *)ccg_relattn_pf_ring_k<8, true,  float>,  (const void *)ccg_relattn_pf_ring_k<4, true,  float>,
        (const void *)ccg_relattn_pf_ring_k<8, false, __half>, (const void *)ccg_relattn_pf_ring_k<4, false, __half>,
        (const void *)ccg_relattn_pf_tc_f16_k<false, true, false, true, 2, true>,
        (const void *)ccg_relattn_pf_tc_f16_k<false, true, true,  true, 2, true>,
        (const void *)ccg_relattn_pf_tc_f16_k<true,  true, false, true, 2, true>,
        (const void *)ccg_relattn_pf_tc_f16_k<true,  true, true,  true, 2, true>,
        (const void *)ccg_relattn_pf_tc_f16_batch_k<false>,
        (const void *)ccg_relattn_pf_tc_f16_batch_k<true>,
        (const void *)ccg_ink2_route_128_k,
    };
    for (size_t k = 0; k < sizeof fns / sizeof fns[0]; k++) (void)cudaFuncGetAttributes(&fa, fns[k]);
    cc_relattn_carve_init(c);
    if (H > 0 && hd > 0 && max_t > 0) {
        const size_t nc = (size_t)((max_t + 127) / 128);
        size_t need = (size_t)H * nc * (size_t)(hd + 4) * sizeof(float) + 256u;
        if (need < (1u << 20)) need = 1u << 20;
        if (need > c->adec_bytes) {
            void *p = nullptr;
            if (cudaMalloc(&p, need) == cudaSuccess) {
                if (c->adec) {
                    if (c->adec_n_old == 4) { (void)cudaStreamSynchronize(c->stream); cc_adec_reap(c); }
                    c->adec_old[c->adec_n_old++] = c->adec;
                }
                c->adec = (float *)p; c->adec_bytes = need;
            }
        }
    }
    (void)cudaGetLastError();
    (void)coli_cuda_ink2_pf_prewarm(c->device, warm_rows, K, D, I, E, (void *)c->stream);
#else
    (void)warm_rows; (void)K; (void)D; (void)I; (void)E; (void)H; (void)hd; (void)max_t;
#endif
    return 1;
}
