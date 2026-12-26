/* cuda_ink2_chain.h -- Inkling-2's optional CUDA chain. The public table in cuda_chain.h and this one share
 * buffers, a stream and the fields through probe_qwen36_profile. Their tails and capability
 * bits are different contracts: ask for the private version, never infer it from the public size. */
#ifndef COLI_CUDA_INK2_CHAIN_H
#define COLI_CUDA_INK2_CHAIN_H
#include "cuda_chain.h"
#ifdef __cplusplus
extern "C" {
#endif

/* v1 had device head operations in the middle of the table and different router arguments. */
#define CC_INK2_CHAIN_VERSION 2u
#define CC_DEV_NOZERO  3
#define CC_NORM_DISC_X  16   /* drop x's row from L2 (discard.global.L2, 128-byte aligned) once it is in registers */

typedef struct {
    int S, C, CK, x_off, x_row, w_off, ring_off, y_off, y_row, res_off, res_row, blk_off, blk_row, post;
    float fc;
} CcSconvFused;
typedef struct { int S, KV, hd, pb, cap, ks_off, vs_off, kv_row; } CcInk2KvScatter;
typedef struct { int S, D, count, flags, x_off, y_stride; int w_off[3]; float eps, div_fc; } CcInk2NormMulti;
typedef struct {
    int S, H, KV, hd, dr, q_off, q_row, r_off, r_row, k_off, v_off, kv_row, qc_off, rc_off;
    float qk_thr, rel_thr, eps;
} CcInk2QkrvPrep;
typedef struct {
    int H, KV, CK;
    int q_off, r_off, k_off, v_off;
    int qc_off, rc_off;
    int cw0_off, cw1_off, rk_off, rv_off;
    int dyn_k_off, dyn_v_off;
    float fc, qk_thr, rel_thr, eps;
} CcInk2KvConvQkrvS1;
typedef struct { int S, D, nb, nq, x_off, x_row, b_off, b_row, w_off, y_row; float eps, scale; } CcInk2MixMulti;
/* Inkling-2-Mini bit-exact on-device prefill MoE (cc_ink2_l4_caps' CC_INK2_L4_PREFILL_MOE):
 * host routes logits with its own expf and builds sorted expert runs [ofs[e], ofs[e]+cnt[e]);
 * device gathers(+xgsc) from x, computes grouped NVFP4 (or per-expert block GEMV/GEMM) Gate/Up,
 * contiguous SiTU-GLU (cu_act_k arithmetic), Down into aliased dY = dX, and exact kk=0..K-1
 * scatter-sum into y (ch->mo) matching the host compiler's FMA contraction. */
typedef struct {
    int S, E, K, D, I, fmt, fmt_d, tot, xscaled, host_fma;
    float act_a, act_b;
    const CcExpert *tabh;
    const float *xgsc;
    const int *ofs;
    const int *cnt;
    const int *tok_of_pos;
    const int *exp_of_pos;
    const int *pos_of_rk;
    const float *w_eff;
    int dev_routed;   /* device supplies indices and unscaled routing weights; xgsc and xdsc belong to the layer */
    const float *xdsc;
    int moe_rows;     /* 1: a prompt chunk's rows go the CC_INK2_L4_MOE_ROWS way, every one on the HMMA tiles */
} CcInk2PrefillMoe;
/* the routing of a chunk's rows on the device (CC_INK2_L4_MOE_ROWS): the sigmoid is the card's own expf */
typedef struct {
    int S, E, K;
    size_t rb_off;   /* in floats in prm */
    float rscale;
} CcInk2PfRouteDev;
typedef struct {
    int S, E, K;
    int win_idx, max_wins, row_ofs, max_rows;
    size_t rb_off;
    float rscale;
    int disc_lg;
    CcBuf *disc_buf;
    void *disc_d;
} CcInk2PfRouteWin;
typedef struct {
    int M_sb, n_wins, E, K, D, I, fmt, fmt_d, xscaled, host_fma;
    float act_a, act_b;
    const CcExpert *tabh;
    const float *xgsc;
    const float *xdsc;
    const int *win_rows;   /* [n_wins] rows per window */
    const int *win_ofs;    /* [n_wins] cumulative row_ofs[w] */
    const int *win_cnt;    /* [n_wins * E] routed count per (w, e) from CC_DOWN */
    int moe_rows;
    int nq_is_fp16;        /* 1 when x_sb already holds xh in FP16, from phase A */
} CcInk2PrefillMoeVm;

/* the attention of G = 2..4 contiguous full windows in one launch, its scratch in the VM arena (no extra VRAM) */
typedef struct {
    int G;
    int pb[4];
    int tau_off[4];
    int sink_off[4];
    CcBuf *kc[4], *vc[4];
    CcBuf *kn[4], *vn[4];
} CcInk2RelAttnBatch;

typedef struct ColiCudaInk2ChainOps {
#include "cuda_chain_prefix.inc"
    /* ink2_prefill_moe: Inkling-2-Mini bit-exact on-device prefill MoE (CC_INK2_L4_PREFILL_MOE) */
    int  (*ink2_prefill_moe)(CcBuf *x, CcBuf *y, const CcInk2PrefillMoe *p);
    /* ink2_prewarm: Inkling-2-Mini startup prewarm (kernel attrs, adec, pf_moe scratch, hcgp) */
    int  (*ink2_prewarm)(int warm_rows, int K, int D, int I, int E, int H, int hd, int max_t);
    /* Inkling-2's bit-identical fusions (CC_INK2_L4_FUSIONS), appended after Qwen3.6's ops */
    int  (*ink2_loopgate)(ColiCudaTensor *tf, ColiCudaTensor *tg, CcBuf *z, CcBuf *h, CcBuf *msg, CcBuf *y, int S);
    int  (*ink2_sconv_fused)(CcBuf *x, CcBuf *w, CcBuf *ring, CcBuf *y, CcBuf *res, CcBuf *blk, const CcSconvFused *p);
    int  (*ink2_dconv_pf)(CcBuf *x, CcBuf *dyn, CcBuf *st, CcBuf *ring, CcBuf *y, const CcInk2Dconv *p);
    int  (*ink2_kv_scatter)(CcBuf *kc, CcBuf *vc, CcBuf *kvs, const CcInk2KvScatter *p);
    int  (*ink2_norm_multi)(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2, const CcInk2NormMulti *p);
    int  (*ink2_qkrv_prep)(CcBuf *q, CcBuf *r, CcBuf *kvs, CcBuf *prm, const CcInk2QkrvPrep *p);
    int  (*ink2_mix_multi)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2, CcBuf *y3, const CcInk2MixMulti *p);
    int  (*relattn_gated)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p);
    /* Inkling-2's one-row decode, its mixes and its routing */
    int  (*ink2_mix_norm)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, const CcInk2Mix *pm, int nw_off, float norm_eps, float div_fc);
    int  (*ink2_mix_multi_norm)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2, const CcInk2MixMulti *pm,
                                int nw0, int nw1, int nw2, float norm_eps);
    int  (*ink2_route_128)(CcBuf *logits, CcBuf *bias, CcBuf *ids, CcBuf *w, const CcRoute *p);
    int  (*ink2_qkrvag_s1)(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv, ColiCudaTensor *tr, ColiCudaTensor *tag,
                           CcBuf *xq, CcBuf *xk, CcBuf *xv, CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt);
    /* Inkling-2's one-row decode: the ops that write and read Q8 rows quantized once, and the fast attention */
    int  (*ink2_mix_norm_q8)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, CcBuf *q8_out, const CcInk2Mix *pm, int nw_off, float norm_eps, float div_fc);
    int  (*ink2_mix_multi_norm_q8)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2, CcBuf *q8_out,
                                   const CcInk2MixMulti *pm, int nw0, int nw1, int nw2, float norm_eps);
    int  (*ink2_norm_multi_q8)(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2, CcBuf *q8_out,
                               const CcInk2NormMulti *p);
    int  (*ink2_relattn_s1)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *q8_out, CcBuf *kvs, CcBuf *r, CcBuf *relp,
                            CcBuf *tau, CcBuf *gate, CcBuf *pos_dev, const CcRelAttn *p, int force_split, int nc_grid);
    int  (*ink2_q8_s1_preq)(ColiCudaTensor *t, CcBuf *xq8, CcBuf *y);
    int  (*ink2_qkrvag_s1_preq)(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv, ColiCudaTensor *tr, ColiCudaTensor *tag,
                                CcBuf *xq8, int nmat, CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt);
    int  (*ink2_moe_s1_preq)(CcBuf *tab, CcBuf *xq8, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, const CcMoe *p);
    /* Inkling-2's prompt routing on the device, bit-identical to the host's */
    int  (*ink2_pf_route_dev)(CcBuf *lg, CcBuf *prm, CcBuf *cnt_out, const CcInk2PfRouteDev *p);
    /* Inkling-2's prompt projections and fused loop gate */
    int  (*ink2_qkrvag_pf)(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv, ColiCudaTensor *tr, ColiCudaTensor *tag,
                           CcBuf *xq, CcBuf *xk, CcBuf *xv, CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt, int S);
    int  (*ink2_loopgate_pf)(ColiCudaTensor *tdown, ColiCudaTensor *tf, ColiCudaTensor *tg,
                             CcBuf *h, CcBuf *msg, CcBuf *lz, CcBuf *y, int S, float eps);
    int  (*ink2_f32_gemm_pf)(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S);
    int  (*ink2_moe_sum_join_s1)(CcBuf *tab, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *prm,
                                 CcBuf *ring, CcBuf *res, CcBuf *out, const CcMoe *p, const CcSconvFused *sf);
    int  (*ink2_conv_qkrv_s1)(CcBuf *q, CcBuf *r, CcBuf *kv, CcBuf *dyn, CcBuf *prm,
                              CcBuf *ring, const CcInk2KvConvQkrvS1 *p);
    int  (*ink2_norm_gate_s1)(ColiCudaTensor *weights, CcBuf *h, CcBuf *msg, CcBuf *z, float eps);
    /* Inkling-2's prompt, bit-identical: the Q8_0 embedding on the GPU, BF16 + 2xTF32 GEMMs with split-K in L2,
     * the loop pass's preparation and the three-way loop gate */
    int  (*ink2_f32_bf16_prep)(ColiCudaTensor *t, const float *host_w);
    int  (*ink2_embd_q8)(CcBuf *emb_q8, CcBuf *ids, CcBuf *prm, int nw_off, CcBuf *y, int S, float eps);
    int  (*ink2_mix_rms)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, CcBuf *r_out, int r_off, const CcInk2Mix *pm, float norm_eps);
    int  (*ink2_mix_multi_rms)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2, CcBuf *r_out, int r_off,
                               const CcInk2MixMulti *pm, float norm_eps);
    int  (*ink2_loop_prep_pf)(CcBuf *x, CcBuf *xpre, CcBuf *blk, CcBuf *prm, CcBuf *vr_buf, CcBuf *meta_buf,
                              int S, int maxb, int blk_slot, int n_layers, int lq_off, float mix_eps, float scale, float norm_eps);
    int  (*ink2_loopgate_prep_pf)(ColiCudaTensor *const *t_lg, int n_gates, int n_layers, int l_idx, int gate0,
                                  CcBuf *h0, CcBuf *h1, CcBuf *h2, CcBuf *vr_buf, CcBuf *meta_buf, int r_h_off,
                                  CcBuf *lz_buf, CcBuf *y0, CcBuf *y1, CcBuf *y2, int S);
    /* Inkling-2's prompt, bit-identical: a short convolution, the K/V preparation and the ring scatter in one launch */
    int  (*ink2_sconv_pf_1l)(CcBuf *x, CcBuf *w, CcBuf *ring_in, CcBuf *ring_out, CcBuf *y, CcBuf *res, CcBuf *blk,
                             const CcSconvFused *p);
    int  (*ink2_kv_sconv_prep_pf)(CcBuf *x_kv, CcBuf *prm, CcBuf *ring_k_in, CcBuf *ring_k_out,
                                  CcBuf *ring_v_in, CcBuf *ring_v_out, CcBuf *kc_dst, CcBuf *vc_dst,
                                  int S, int KV, int CK, int vs_off, int wk_off, int wv_off, int rk_off, int rv_off,
                                  int pb, int cap, float fc, float qk_thr, float eps);
    int  (*ink2_kv_dconv_prep_pf)(CcBuf *x_kv, CcBuf *dyn_k, CcBuf *dyn_v, CcBuf *prm,
                                  CcBuf *ring_k_in, CcBuf *ring_k_out, CcBuf *ring_v_in, CcBuf *ring_v_out,
                                  CcBuf *kc_dst, CcBuf *vc_dst, int S, int KV, int CK, int vs_off,
                                  int stk_off, int stv_off, int rk_off, int rv_off,
                                  int pb, int cap, float fc, float qk_thr, float eps);
    int  (*ink2_qr_clip_pf)(CcBuf *q, CcBuf *r, CcBuf *prm, int S, int H, int qc_off, int rc_off,
                            float qk_thr, float rel_thr);
    int  (*ink2_relattn_pf)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kc_new, CcBuf *vc_new, CcBuf *o,
                            CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p);
    int  (*ink2_kv_ring_merge)(CcBuf *kc_dst, CcBuf *vc_dst, CcBuf *kc_src, CcBuf *vc_src,
                               int S, int KV, int pb, int cap);
    /* Inkling-2's experts, bit-identical: a reversible repack into [O/16, I/128] tiles, dX, dG and dY kept out of
     * DRAM, L2 discards */
    int  (*ink2_expert_repack)(CcExpert *tabh, const int *fmts, const int *fmtds, const char *dm_on,
                               int n_layers, int E, int D, int I, int target_planar);
    int  (*ink2_discard_l2)(CcBuf *buf, size_t byte_off, size_t bytes);
    /* Inkling-2's prompt experts, bit-identical: several windows visit-major, in super-waves that fit L2, mo_win
     * kept in L2 */
    CcBuf *(*buf_view)(CcBuf *view, CcBuf *base, size_t byte_off, size_t bytes);
    int  (*ink2_pf_route_win)(CcBuf *lg, CcBuf *prm, CcBuf *cnt_out, const CcInk2PfRouteWin *p);
    int  (*ink2_prefill_moe_vm_prep)(CcBuf *x_sb, const CcInk2PrefillMoeVm *p);
    int  (*ink2_prefill_moe_vm_scatter)(CcBuf **mo_view_io, int win_idx, int n_w, int row_ofs_w, int K, int D,
                                        int host_fma, int is_last_win);
    int  (*ink2_dense_q8_repack)(ColiCudaTensor *const *ts, int n_tensors, int target_planar);
    int  (*relattn_kv16)(int on);
    int  (*ink2_kv_sconv_prep_pf_h)(CcBuf *x_kv, CcBuf *prm, CcBuf *ring_k_in, CcBuf *ring_k_out,
                                    CcBuf *ring_v_in, CcBuf *ring_v_out, CcBuf *kc_dst, CcBuf *vc_dst, CcBuf *kvs_dst,
                                    int S, int KV, int CK, int vs_off, int wk_off, int wv_off, int rk_off, int rv_off,
                                    int pb, int cap, float fc, float qk_thr, float eps);
    int  (*ink2_kv_dconv_prep_pf_h)(CcBuf *x_kv, CcBuf *dyn_k, CcBuf *dyn_v, CcBuf *prm,
                                    CcBuf *ring_k_in, CcBuf *ring_k_out, CcBuf *ring_v_in, CcBuf *ring_v_out,
                                    CcBuf *kc_dst, CcBuf *vc_dst, CcBuf *kvs_dst,
                                    int S, int KV, int CK, int vs_off, int stk_off, int stv_off, int rk_off, int rv_off,
                                    int pb, int cap, float fc, float qk_thr, float eps);
    int  (*ink2_f32_to_f16)(CcBuf *src_f32, CcBuf *dst_f16, size_t dst_h_off, size_t count);
    int  (*ink2_prefill_moe_vm_scatter_sconv)(CcBuf *vw_x, CcBuf *prm, CcBuf *ring_in, CcBuf *ring_out,
                                              int win_idx, int n_w, int row_ofs_w, int w_off, int ring_off,
                                              float fc, int host_fma);
    int  (*ink2_relattn_qr_pf)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kc_new, CcBuf *vc_new, CcBuf *o,
                               CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p,
                               int qc_off, int rc_off, float qk_thr, float rel_thr);
    /* Inkling-2's prompt, bit-identical: the attention's FP16 output straight into O_proj, norms and mixes that
     * write FP32 and FP16 at once, L2 discards of three buffers */
    int  (*ink2_qkrvag_f16x_ok)(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                ColiCudaTensor *tr, ColiCudaTensor *tag, int S);
    int  (*ink2_qkrvag_f16x_pf)(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                ColiCudaTensor *tr, ColiCudaTensor *tag,
                                CcBuf *xhq, size_t xhq_h_off, CcBuf *xhk, size_t xhk_h_off, CcBuf *xhv, size_t xhv_h_off,
                                CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt, int S);
    int  (*ink2_q8_f16x_ok)(ColiCudaTensor *t, int S);
    int  (*ink2_q8_gemm_f16x_pf)(ColiCudaTensor *t, CcBuf *xh, size_t xh_h_off, CcBuf *y, size_t yo, int S);
    int  (*ink2_relattn_qr_f16o_pf)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kc_new, CcBuf *vc_new, CcBuf *o,
                                    CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p,
                                    int qc_off, int rc_off, float qk_thr, float rel_thr, int o_is_f16);
    int  (*ink2_mix_norm_f16)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, CcBuf *h_out, size_t h_off, int h_clamp,
                              const CcInk2Mix *pm, int nw_off, float norm_eps, float div_fc);
    int  (*ink2_mix_multi_norm_f16)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                    CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                                    const CcInk2MixMulti *pm, int nw0, int nw1, int nw2, float norm_eps);
    int  (*ink2_norm_multi_f16)(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                                const CcInk2NormMulti *p);
    int  (*ink2_discard_l2_3)(CcBuf *b0, CcBuf *b1, CcBuf *b2, size_t bytes);
    int  (*ink2_norm_multi_r)(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                              CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                              CcBuf *r_out, int r_off, const CcInk2NormMulti *p);
    int  (*ink2_f32_gemm_norm_pf)(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *w_norm, int wn_off,
                                  CcBuf *r_norm, int rn_off, CcBuf *y, size_t yo, int S);
    int  (*ink2_pf_router_fused)(ColiCudaTensor *t_rt, CcBuf *x, size_t xo, CcBuf *w_norm, int wn_off,
                                 CcBuf *r_norm, int rn_off, CcBuf *prm, CcBuf *cnt_out,
                                 const CcInk2PfRouteWin *p, int disc_x);
    int  (*ink2_f32_gemm_norm3_pf)(ColiCudaTensor *const t[3], CcBuf *const x[3], CcBuf *w_norm, const int wn_off[3],
                                   CcBuf *r_norm, const int rn_off[3], CcBuf *const y[3], const size_t yo[3], int S);
    CcBuf *(*ink2_vm_arena_view)(CcBuf *view, size_t byte_off, size_t bytes);
    int  (*ink2_relattn_batch_pf)(CcBuf *q, CcBuf *o, CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate,
                                  const CcRelAttn *p, const CcInk2RelAttnBatch *b,
                                  int qc_off, int rc_off, float qk_thr, float rel_thr, int o_is_f16);
    /* A decode capture contains only device work on the chain stream. end(0) discards it. */
    int   (*ink2_graph_begin)(CcBuf *position);
    void *(*ink2_graph_end)(int keep);
    int   (*ink2_graph_launch)(void *graph);
    void  (*ink2_graph_free)(void *graph);
    /* the decode's merged launches; each returns -1 when it would not reproduce the launches it replaces */
    int   (*ink2_loopgate3)(ColiCudaTensor *const *td, ColiCudaTensor *const *tf, ColiCudaTensor *const *tg,
                            CcBuf *const *h, CcBuf *const *msg, CcBuf *const *y, CcBuf *z, float eps);
    int   (*ink2_sconv_fused_kvs)(CcBuf *x, CcBuf *w, CcBuf *ring, CcBuf *y, CcBuf *res, CcBuf *blk, const CcSconvFused *p,
                                  CcBuf *kc, CcBuf *vc, CcBuf *kvs, const CcInk2KvScatter *q);
    int   (*ink2_mix_pair)(CcBuf *xa, CcBuf *ba, CcBuf *const *ya, const CcInk2MixMulti *pa,
                           CcBuf *xb, CcBuf *bb, CcBuf *const *yb, const CcInk2MixMulti *pb, CcBuf *prm);
    int   (*ink2_conv_qkrv_sink_s1)(CcBuf *q, CcBuf *r, CcBuf *kv, CcBuf *dyn, CcBuf *prm, CcBuf *ring,
                                    const CcInk2KvConvQkrvS1 *p, ColiCudaTensor *ts, CcBuf *sx, CcBuf *sy, size_t sy_off);
    int   (*ink2_f32_gemv_pair)(ColiCudaTensor *t0, CcBuf *x0, CcBuf *y0, size_t y0_off,
                                ColiCudaTensor *t1, CcBuf *x1, CcBuf *y1, size_t y1_off);
    /* a card's Q36_GPU_* before the chain has a context on it: the engine plans the device's memory, and with
     * it which forward runs (inkling2_cuda_profile.h), at the tier's start */
    int   (*ink2_device_profile)(int device);
    /* Shared-arithmetic prompt extensions. Optional even with a matched profile. */
    int   (*ink2_shared_table)(CcBuf *table, CcBuf *scratch);
    int   (*ink2_prime_f8mm)(ColiCudaTensor *q, CcBuf *x, CcBuf *y, CcBuf *scr, CcBuf *ws);
    int   (*ink2_gate_pack)(ColiCudaTensor *const *matrices, int count, CcBuf *packed);
    int   (*ink2_gate_pf)(CcBuf *packed, int index, CcBuf *h, CcBuf *msg, CcBuf *y, CcBuf *xh, CcBuf *part,
                          CcBuf *z, int rows, float eps);
    int   (*ink2_short_moe)(CcBuf *table, CcBuf *x, CcBuf *y, const CcMoe *p);
} ColiCudaInk2ChainOps;
#define CC_INK2_L4_S1_FUSIONS 4096
#define CC_INK2_L4_MOE_ROWS    8192
#define CC_INK2_L4_SHARED_TILES 16384 /* shared NVFP4 decoder reads the grouped prefill layout */
#define CC_INK2_L4_MOE         1   /* cc_moe's act 1, esc_off, planar 2 entries and NVFP4 (fmt 140) in a decode step's rows */
#define CC_INK2_L4_LOOPGATE    2   /* cc_ew's CC_EW_LOOPGATE */
#define CC_INK2_L4_PREFILL_MOE 4   /* ink2_prefill_moe: bit-exact on-device prefill MoE (CPU routing, grouped GPU experts) */
#define CC_INK2_L4_FUSIONS     8   /* Inkling-2-Mini bit-exact CUDA chain fusions (loopgate/sconv/dconv/kv/norm/qkrv/mix/relattn_gated) */
#define CC_INK2_L4_DEC_ROW     16   /* one-row decode: Q8 rows quantized once, cp.async MoE, fast relattn_s1 */
#define CC_INK2_L4_PF_DEV_ROUTE 32 /* the routing of a chunk's rows on the device, with the card's expf */
#define CC_INK2_L4_PF_PROJ     64  /* the prompt: Q8_0 five-matrix projection, fused loop gate, narrow-O f32t GEMM */
#define CC_INK2_L4_PF_BF16        128  /* the prompt: Q8_0 embedding on the GPU, BF16 + 2xTF32 with split-K in L2, loop_prep_pf */
#define CC_INK2_L4_PF_CONV_KV     256  /* the prompt: convolution, K/V preparation and scatter in one launch */
#define CC_INK2_L4_PF_MOE_TILES   512  /* the prompt's experts: [O/16, I/128] tiles, no dX or Wraw in shared memory, Simt8, L2 column slices */
#define CC_INK2_L4_PF_VISIT_MAJOR 1024 /* the prompt's experts over several windows, visit-major, in L2 super-waves, the short convolution in place */

COLI_CUDA_DLLEXPORT const ColiCudaInk2ChainOps *coli_cuda_ink2_chain_ops(uint32_t version);

#ifndef COLI_CUDA_CHAIN_NO_WRAPPERS
static inline const ColiCudaInk2ChainOps *cc_ink2_ops(void) {
    static const ColiCudaInk2ChainOps *ops;
    static int asked;
    if (!asked) {
        asked = 1;
        if (cc_ops()) ops = coli_cuda_ink2_chain_ops(CC_INK2_CHAIN_VERSION);
        if (ops && ops->size < CC_OPS_BASE_SIZE) ops = NULL;
    }
    return ops;
}
static inline int cc_ink2_l4_caps(void) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_caps) + sizeof t->ink2_caps && t->ink2_caps ? t->ink2_caps() : 0;
}
/* One owner for a whole conversation. Width, ready row count and optional decode fusions
 * are not part of this choice; the single path checks each fusion before using it. */
static inline int cc_ink2_single_ready(int slots) {
    if (slots != 1) return 0;
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_device_profile) + sizeof t->ink2_device_profile &&
           t->relattn && t->ink2_mix && t->ink2_prefill_moe && (cc_ink2_l4_caps() & CC_INK2_L4_PREFILL_MOE);
}
static inline int cc_ink2_shared_table(CcBuf *table, CcBuf *scratch) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_shared_table) + sizeof t->ink2_shared_table &&
           t->ink2_shared_table && t->ink2_shared_table(table, scratch);
}
static inline int cc_ink2_prime_f8mm(ColiCudaTensor *q, CcBuf *x, CcBuf *y, CcBuf *scr, CcBuf *ws) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_prime_f8mm) + sizeof t->ink2_prime_f8mm &&
           t->ink2_prime_f8mm ? t->ink2_prime_f8mm(q, x, y, scr, ws) : -1;
}
static inline const ColiCudaInk2ChainOps *cc_ink2_gate_pf_ops(void) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_gate_pf) + sizeof t->ink2_gate_pf &&
           t->ink2_gate_pack && t->ink2_gate_pf ? t : NULL;
}
static inline int cc_ink2_short_moe(CcBuf *table, CcBuf *x, CcBuf *y, const CcMoe *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_short_moe) + sizeof t->ink2_short_moe &&
           t->ink2_short_moe ? t->ink2_short_moe(table, x, y, p) : -1;
}
static inline int cc_ink2_device_profile(int device) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_device_profile) + sizeof t->ink2_device_profile &&
           t->ink2_device_profile ? t->ink2_device_profile(device) : 0;
}
static inline int cc_ink2_l4_relattn(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, const CcRelAttn *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, relattn) + sizeof t->relattn && t->relattn
               ? t->relattn(q, kc, vc, o, kvs, r, relp, tau, p) : 0;
}
static inline int cc_ink2_l4_mix(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, const CcInk2Mix *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_mix) + sizeof t->ink2_mix && t->ink2_mix
               ? t->ink2_mix(x, blk, prm, y, p) : 0;
}
static inline int cc_ink2_prefill_moe(CcBuf *x, CcBuf *y, const CcInk2PrefillMoe *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_prefill_moe) + sizeof t->ink2_prefill_moe && t->ink2_prefill_moe
               ? t->ink2_prefill_moe(x, y, p) : 0;
}
static inline int cc_ink2_prewarm(int warm_rows, int K, int D, int I, int E, int H, int hd, int max_t) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_prewarm) + sizeof t->ink2_prewarm && t->ink2_prewarm
               ? t->ink2_prewarm(warm_rows, K, D, I, E, H, hd, max_t) : 0;
}
static inline int cc_ink2_loopgate(ColiCudaTensor *tf, ColiCudaTensor *tg, CcBuf *z, CcBuf *h, CcBuf *msg, CcBuf *y, int S) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_loopgate) + sizeof t->ink2_loopgate && t->ink2_loopgate
               ? t->ink2_loopgate(tf, tg, z, h, msg, y, S) : 0;
}
static inline int cc_ink2_sconv_fused(CcBuf *x, CcBuf *w, CcBuf *ring, CcBuf *y, CcBuf *res, CcBuf *blk, const CcSconvFused *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_sconv_fused) + sizeof t->ink2_sconv_fused && t->ink2_sconv_fused
               ? t->ink2_sconv_fused(x, w, ring, y, res, blk, p) : 0;
}
static inline int cc_ink2_dconv_pf(CcBuf *x, CcBuf *dyn, CcBuf *st, CcBuf *ring, CcBuf *y, const CcInk2Dconv *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_dconv_pf) + sizeof t->ink2_dconv_pf && t->ink2_dconv_pf
               ? t->ink2_dconv_pf(x, dyn, st, ring, y, p) : 0;
}
static inline int cc_ink2_kv_scatter(CcBuf *kc, CcBuf *vc, CcBuf *kvs, const CcInk2KvScatter *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_kv_scatter) + sizeof t->ink2_kv_scatter && t->ink2_kv_scatter
               ? t->ink2_kv_scatter(kc, vc, kvs, p) : 0;
}
static inline int cc_ink2_norm_multi(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2, const CcInk2NormMulti *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_norm_multi) + sizeof t->ink2_norm_multi && t->ink2_norm_multi
               ? t->ink2_norm_multi(x0, x1, x2, w, y0, y1, y2, p) : 0;
}
static inline int cc_ink2_qkrv_prep(CcBuf *q, CcBuf *r, CcBuf *kvs, CcBuf *prm, const CcInk2QkrvPrep *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_qkrv_prep) + sizeof t->ink2_qkrv_prep && t->ink2_qkrv_prep
               ? t->ink2_qkrv_prep(q, r, kvs, prm, p) : 0;
}
static inline int cc_ink2_mix_multi(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2, CcBuf *y3, const CcInk2MixMulti *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_mix_multi) + sizeof t->ink2_mix_multi && t->ink2_mix_multi
               ? t->ink2_mix_multi(x, blk, prm, y0, y1, y2, y3, p) : 0;
}
static inline int cc_relattn_gated(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, relattn_gated) + sizeof t->relattn_gated && t->relattn_gated
               ? t->relattn_gated(q, kc, vc, o, kvs, r, relp, tau, gate, p) : 0;
}
static inline int cc_ink2_mix_norm(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, const CcInk2Mix *pm, int nw_off, float norm_eps, float div_fc) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_mix_norm) + sizeof t->ink2_mix_norm && t->ink2_mix_norm
               ? t->ink2_mix_norm(x, blk, prm, y, pm, nw_off, norm_eps, div_fc) : 0;
}
static inline int cc_ink2_mix_multi_norm(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2, const CcInk2MixMulti *pm,
                                         int nw0, int nw1, int nw2, float norm_eps) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_mix_multi_norm) + sizeof t->ink2_mix_multi_norm && t->ink2_mix_multi_norm
               ? t->ink2_mix_multi_norm(x, blk, prm, y0, y1, y2, pm, nw0, nw1, nw2, norm_eps) : 0;
}
static inline int cc_ink2_route_128(CcBuf *logits, CcBuf *bias, CcBuf *ids, CcBuf *w, const CcRoute *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_route_128) + sizeof t->ink2_route_128 && t->ink2_route_128
               ? t->ink2_route_128(logits, bias, ids, w, p) : 0;
}
static inline int cc_ink2_qkrvag_s1(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv, ColiCudaTensor *tr, ColiCudaTensor *tag,
                                    CcBuf *xq, CcBuf *xk, CcBuf *xv, CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    if (!(t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_qkrvag_s1) + sizeof t->ink2_qkrvag_s1 && t->ink2_qkrvag_s1)) return -1;
    return t->ink2_qkrvag_s1(tq, tk, tv, tr, tag, xq, xk, xv, yq, ykv, vs_off, yr, ygt);
}
static inline int cc_ink2_mix_norm_q8(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, CcBuf *q8_out,
                                      const CcInk2Mix *pm, int nw_off, float norm_eps, float div_fc) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_mix_norm_q8) + sizeof t->ink2_mix_norm_q8 && t->ink2_mix_norm_q8
               ? t->ink2_mix_norm_q8(x, blk, prm, y, q8_out, pm, nw_off, norm_eps, div_fc) : 0;
}
static inline int cc_ink2_mix_multi_norm_q8(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2, CcBuf *q8_out,
                                            const CcInk2MixMulti *pm, int nw0, int nw1, int nw2, float norm_eps) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_mix_multi_norm_q8) + sizeof t->ink2_mix_multi_norm_q8 && t->ink2_mix_multi_norm_q8
               ? t->ink2_mix_multi_norm_q8(x, blk, prm, y0, y1, y2, q8_out, pm, nw0, nw1, nw2, norm_eps) : 0;
}
static inline int cc_ink2_norm_multi_q8(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2, CcBuf *q8_out,
                                        const CcInk2NormMulti *p) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_norm_multi_q8) + sizeof t->ink2_norm_multi_q8 && t->ink2_norm_multi_q8
               ? t->ink2_norm_multi_q8(x0, x1, x2, w, y0, y1, y2, q8_out, p) : 0;
}
static inline int cc_ink2_relattn_s1(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *q8_out, CcBuf *kvs, CcBuf *r, CcBuf *relp,
                                     CcBuf *tau, CcBuf *gate, CcBuf *pos_dev, const CcRelAttn *p, int force_split, int nc_grid) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, ink2_relattn_s1) + sizeof t->ink2_relattn_s1 && t->ink2_relattn_s1
               ? t->ink2_relattn_s1(q, kc, vc, o, q8_out, kvs, r, relp, tau, gate, pos_dev, p, force_split, nc_grid) : 0;
}
static inline int cc_ink2_q8_s1_preq(ColiCudaTensor *t, CcBuf *xq8, CcBuf *y) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    if (!(o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_q8_s1_preq) + sizeof o->ink2_q8_s1_preq && o->ink2_q8_s1_preq)) return -1;
    return o->ink2_q8_s1_preq(t, xq8, y);
}
static inline int cc_ink2_qkrvag_s1_preq(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv, ColiCudaTensor *tr, ColiCudaTensor *tag,
                                         CcBuf *xq8, int nmat, CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    if (!(o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_qkrvag_s1_preq) + sizeof o->ink2_qkrvag_s1_preq && o->ink2_qkrvag_s1_preq)) return -1;
    return o->ink2_qkrvag_s1_preq(tq, tk, tv, tr, tag, xq8, nmat, yq, ykv, vs_off, yr, ygt);
}
static inline int cc_ink2_moe_s1_preq(CcBuf *tab, CcBuf *xq8, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, const CcMoe *p) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    if (!(o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_moe_s1_preq) + sizeof o->ink2_moe_s1_preq && o->ink2_moe_s1_preq)) return -1;
    return o->ink2_moe_s1_preq(tab, xq8, ids, w, hid, y, p);
}
static inline int cc_ink2_pf_route_dev(CcBuf *lg, CcBuf *prm, CcBuf *cnt_out, const CcInk2PfRouteDev *p) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_pf_route_dev) + sizeof o->ink2_pf_route_dev && o->ink2_pf_route_dev
               ? o->ink2_pf_route_dev(lg, prm, cnt_out, p) : 0;
}
static inline int cc_ink2_qkrvag_pf(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv, ColiCudaTensor *tr, ColiCudaTensor *tag,
                                    CcBuf *xq, CcBuf *xk, CcBuf *xv, CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt, int S) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    if (!(o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_qkrvag_pf) + sizeof o->ink2_qkrvag_pf && o->ink2_qkrvag_pf)) return -1;
    return o->ink2_qkrvag_pf(tq, tk, tv, tr, tag, xq, xk, xv, yq, ykv, vs_off, yr, ygt, S);
}
static inline int cc_ink2_loopgate_pf(ColiCudaTensor *tdown, ColiCudaTensor *tf, ColiCudaTensor *tg,
                                      CcBuf *h, CcBuf *msg, CcBuf *lz, CcBuf *y, int S, float eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    if (!(o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_loopgate_pf) + sizeof o->ink2_loopgate_pf && o->ink2_loopgate_pf)) return -1;
    return o->ink2_loopgate_pf(tdown, tf, tg, h, msg, lz, y, S, eps);
}
/* the merged decode launches are in this library (the last of them in the table) */
static inline int cc_ink2_l6_ready(void) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_f32_gemv_pair) + sizeof o->ink2_f32_gemv_pair &&
           o->ink2_loopgate3 && o->ink2_sconv_fused_kvs && o->ink2_mix_pair && o->ink2_conv_qkrv_sink_s1 && o->ink2_f32_gemv_pair;
}

static inline int cc_ink2_norm_gate_s1(ColiCudaTensor *weights, CcBuf *h, CcBuf *msg, CcBuf *z, float eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    if (!(o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_norm_gate_s1) + sizeof o->ink2_norm_gate_s1 &&
          o->ink2_norm_gate_s1)) return -1;
    return o->ink2_norm_gate_s1(weights, h, msg, z, eps);
}
static inline int cc_ink2_conv_qkrv_s1(CcBuf *q, CcBuf *r, CcBuf *kv, CcBuf *dyn, CcBuf *prm,
                                      CcBuf *ring, const CcInk2KvConvQkrvS1 *p) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_conv_qkrv_s1) + sizeof o->ink2_conv_qkrv_s1 &&
           o->ink2_conv_qkrv_s1 && o->ink2_conv_qkrv_s1(q, r, kv, dyn, prm, ring, p);
}
static inline int cc_ink2_moe_sum_join_s1(CcBuf *tab, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *prm,
                                         CcBuf *ring, CcBuf *res, CcBuf *out, const CcMoe *p, const CcSconvFused *sf) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_moe_sum_join_s1) + sizeof o->ink2_moe_sum_join_s1 &&
           o->ink2_moe_sum_join_s1 && o->ink2_moe_sum_join_s1(tab, ids, w, hid, prm, ring, res, out, p, sf);
}
static inline int cc_ink2_f32_gemm_pf(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    if (!(o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_f32_gemm_pf) + sizeof o->ink2_f32_gemm_pf && o->ink2_f32_gemm_pf)) return -1;
    return o->ink2_f32_gemm_pf(t, x, xo, y, yo, S);
}
static inline int cc_ink2_f32_bf16_prep(ColiCudaTensor *t, const float *host_w) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_f32_bf16_prep) + sizeof o->ink2_f32_bf16_prep &&
           o->ink2_f32_bf16_prep ? o->ink2_f32_bf16_prep(t, host_w) : 0;
}
static inline int cc_ink2_embd_q8(CcBuf *emb_q8, CcBuf *ids, CcBuf *prm, int nw_off, CcBuf *y, int S, float eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_embd_q8) + sizeof o->ink2_embd_q8 &&
           o->ink2_embd_q8 ? o->ink2_embd_q8(emb_q8, ids, prm, nw_off, y, S, eps) : 0;
}
static inline int cc_ink2_mix_rms(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, CcBuf *r_out, int r_off,
                                  const CcInk2Mix *pm, float norm_eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_mix_rms) + sizeof o->ink2_mix_rms &&
           o->ink2_mix_rms ? o->ink2_mix_rms(x, blk, prm, y, r_out, r_off, pm, norm_eps) : 0;
}
static inline int cc_ink2_mix_multi_rms(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                        CcBuf *r_out, int r_off, const CcInk2MixMulti *pm, float norm_eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_mix_multi_rms) + sizeof o->ink2_mix_multi_rms &&
           o->ink2_mix_multi_rms ? o->ink2_mix_multi_rms(x, blk, prm, y0, y1, y2, r_out, r_off, pm, norm_eps) : 0;
}
static inline int cc_ink2_loop_prep_pf(CcBuf *x, CcBuf *xpre, CcBuf *blk, CcBuf *prm, CcBuf *vr_buf, CcBuf *meta_buf,
                                       int S, int maxb, int blk_slot, int n_layers, int lq_off,
                                       float mix_eps, float scale, float norm_eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_loop_prep_pf) + sizeof o->ink2_loop_prep_pf &&
           o->ink2_loop_prep_pf
               ? o->ink2_loop_prep_pf(x, xpre, blk, prm, vr_buf, meta_buf, S, maxb, blk_slot, n_layers, lq_off, mix_eps, scale, norm_eps)
               : 0;
}
static inline int cc_ink2_loopgate_prep_pf(ColiCudaTensor *const *t_lg, int n_gates, int n_layers, int l_idx, int gate0,
                                           CcBuf *h0, CcBuf *h1, CcBuf *h2, CcBuf *vr_buf, CcBuf *meta_buf, int r_h_off,
                                           CcBuf *lz_buf, CcBuf *y0, CcBuf *y1, CcBuf *y2, int S) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    if (!(o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_loopgate_prep_pf) + sizeof o->ink2_loopgate_prep_pf &&
          o->ink2_loopgate_prep_pf)) return -1;
    return o->ink2_loopgate_prep_pf(t_lg, n_gates, n_layers, l_idx, gate0, h0, h1, h2, vr_buf, meta_buf, r_h_off, lz_buf, y0, y1, y2, S);
}
static inline int cc_ink2_sconv_pf_1l(CcBuf *x, CcBuf *w, CcBuf *ring_in, CcBuf *ring_out, CcBuf *y, CcBuf *res, CcBuf *blk,
                                      const CcSconvFused *p) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_sconv_pf_1l) + sizeof o->ink2_sconv_pf_1l &&
           o->ink2_sconv_pf_1l ? o->ink2_sconv_pf_1l(x, w, ring_in, ring_out, y, res, blk, p) : 0;
}
static inline int cc_ink2_kv_sconv_prep_pf(CcBuf *x_kv, CcBuf *prm, CcBuf *ring_k_in, CcBuf *ring_k_out,
                                           CcBuf *ring_v_in, CcBuf *ring_v_out, CcBuf *kc_dst, CcBuf *vc_dst,
                                           int S, int KV, int CK, int vs_off, int wk_off, int wv_off, int rk_off, int rv_off,
                                           int pb, int cap, float fc, float qk_thr, float eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_kv_sconv_prep_pf) + sizeof o->ink2_kv_sconv_prep_pf &&
           o->ink2_kv_sconv_prep_pf
               ? o->ink2_kv_sconv_prep_pf(x_kv, prm, ring_k_in, ring_k_out, ring_v_in, ring_v_out, kc_dst, vc_dst,
                                          S, KV, CK, vs_off, wk_off, wv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps)
               : 0;
}
static inline int cc_ink2_kv_dconv_prep_pf(CcBuf *x_kv, CcBuf *dyn_k, CcBuf *dyn_v, CcBuf *prm,
                                           CcBuf *ring_k_in, CcBuf *ring_k_out, CcBuf *ring_v_in, CcBuf *ring_v_out,
                                           CcBuf *kc_dst, CcBuf *vc_dst, int S, int KV, int CK, int vs_off,
                                           int stk_off, int stv_off, int rk_off, int rv_off,
                                           int pb, int cap, float fc, float qk_thr, float eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_kv_dconv_prep_pf) + sizeof o->ink2_kv_dconv_prep_pf &&
           o->ink2_kv_dconv_prep_pf
               ? o->ink2_kv_dconv_prep_pf(x_kv, dyn_k, dyn_v, prm, ring_k_in, ring_k_out, ring_v_in, ring_v_out,
                                          kc_dst, vc_dst, S, KV, CK, vs_off, stk_off, stv_off, rk_off, rv_off,
                                          pb, cap, fc, qk_thr, eps)
               : 0;
}
static inline int cc_ink2_qr_clip_pf(CcBuf *q, CcBuf *r, CcBuf *prm, int S, int H, int qc_off, int rc_off,
                                     float qk_thr, float rel_thr) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_qr_clip_pf) + sizeof o->ink2_qr_clip_pf &&
           o->ink2_qr_clip_pf ? o->ink2_qr_clip_pf(q, r, prm, S, H, qc_off, rc_off, qk_thr, rel_thr) : 0;
}
static inline int cc_ink2_relattn_pf(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kc_new, CcBuf *vc_new, CcBuf *o,
                                     CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p) {
    const ColiCudaInk2ChainOps *o_ops = cc_ink2_ops();
    return o_ops && o_ops->size >= offsetof(ColiCudaInk2ChainOps, ink2_relattn_pf) + sizeof o_ops->ink2_relattn_pf &&
           o_ops->ink2_relattn_pf ? o_ops->ink2_relattn_pf(q, kc, vc, kc_new, vc_new, o, r, relp, tau, gate, p) : 0;
}
static inline int cc_ink2_kv_ring_merge(CcBuf *kc_dst, CcBuf *vc_dst, CcBuf *kc_src, CcBuf *vc_src,
                                        int S, int KV, int pb, int cap) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_kv_ring_merge) + sizeof o->ink2_kv_ring_merge &&
           o->ink2_kv_ring_merge ? o->ink2_kv_ring_merge(kc_dst, vc_dst, kc_src, vc_src, S, KV, pb, cap) : 0;
}
static inline int cc_ink2_expert_repack(CcExpert *tabh, const int *fmts, const int *fmtds, const char *dm_on,
                                        int n_layers, int E, int D, int I, int target_planar) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_expert_repack) + sizeof o->ink2_expert_repack &&
           o->ink2_expert_repack
               ? o->ink2_expert_repack(tabh, fmts, fmtds, dm_on, n_layers, E, D, I, target_planar)
               : 0;
}
static inline int cc_ink2_discard_l2(CcBuf *buf, size_t byte_off, size_t bytes) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_discard_l2) + sizeof o->ink2_discard_l2 &&
           o->ink2_discard_l2 ? o->ink2_discard_l2(buf, byte_off, bytes) : 1;
}
static inline CcBuf *cc_ink2_buf_view(CcBuf *view, CcBuf *base, size_t byte_off, size_t bytes) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, buf_view) + sizeof o->buf_view &&
           o->buf_view ? o->buf_view(view, base, byte_off, bytes) : NULL;
}
static inline int cc_ink2_pf_route_win(CcBuf *lg, CcBuf *prm, CcBuf *cnt_out, const CcInk2PfRouteWin *p) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_pf_route_win) + sizeof o->ink2_pf_route_win &&
           o->ink2_pf_route_win ? o->ink2_pf_route_win(lg, prm, cnt_out, p) : 0;
}
static inline int cc_ink2_prefill_moe_vm_prep(CcBuf *x_sb, const CcInk2PrefillMoeVm *p) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_prefill_moe_vm_prep) + sizeof o->ink2_prefill_moe_vm_prep &&
           o->ink2_prefill_moe_vm_prep ? o->ink2_prefill_moe_vm_prep(x_sb, p) : 0;
}
static inline int cc_ink2_prefill_moe_vm_scatter(CcBuf **mo_view_io, int win_idx, int n_w, int row_ofs_w, int K, int D,
                                                 int host_fma, int is_last_win) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_prefill_moe_vm_scatter) + sizeof o->ink2_prefill_moe_vm_scatter &&
           o->ink2_prefill_moe_vm_scatter
               ? o->ink2_prefill_moe_vm_scatter(mo_view_io, win_idx, n_w, row_ofs_w, K, D, host_fma, is_last_win)
               : 0;
}
static inline int cc_ink2_dense_q8_repack(ColiCudaTensor *const *ts, int n_tensors, int target_planar) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_dense_q8_repack) + sizeof o->ink2_dense_q8_repack &&
           o->ink2_dense_q8_repack ? o->ink2_dense_q8_repack(ts, n_tensors, target_planar) : 0;
}
static inline int cc_ink2_l4_kv16_ready(void) {
    const ColiCudaInk2ChainOps *t = cc_ink2_ops();
    return t && t->size >= offsetof(ColiCudaInk2ChainOps, relattn_kv16) + sizeof t->relattn_kv16 && t->relattn_kv16 && cc_kvh_ready();
}
static inline int cc_ink2_l4_kv16(int on) { return cc_ink2_l4_kv16_ready() ? cc_ink2_ops()->relattn_kv16(on) : 0; }
static inline int cc_ink2_kv_sconv_prep_pf_h(CcBuf *x_kv, CcBuf *prm, CcBuf *ring_k_in, CcBuf *ring_k_out,
                                             CcBuf *ring_v_in, CcBuf *ring_v_out, CcBuf *kc_dst, CcBuf *vc_dst, CcBuf *kvs_dst,
                                             int S, int KV, int CK, int vs_off, int wk_off, int wv_off, int rk_off, int rv_off,
                                             int pb, int cap, float fc, float qk_thr, float eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_kv_sconv_prep_pf_h) + sizeof o->ink2_kv_sconv_prep_pf_h &&
           o->ink2_kv_sconv_prep_pf_h
               ? o->ink2_kv_sconv_prep_pf_h(x_kv, prm, ring_k_in, ring_k_out, ring_v_in, ring_v_out, kc_dst, vc_dst, kvs_dst,
                                            S, KV, CK, vs_off, wk_off, wv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps)
               : 0;
}
static inline int cc_ink2_kv_dconv_prep_pf_h(CcBuf *x_kv, CcBuf *dyn_k, CcBuf *dyn_v, CcBuf *prm,
                                             CcBuf *ring_k_in, CcBuf *ring_k_out, CcBuf *ring_v_in, CcBuf *ring_v_out,
                                             CcBuf *kc_dst, CcBuf *vc_dst, CcBuf *kvs_dst,
                                             int S, int KV, int CK, int vs_off, int stk_off, int stv_off, int rk_off, int rv_off,
                                             int pb, int cap, float fc, float qk_thr, float eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_kv_dconv_prep_pf_h) + sizeof o->ink2_kv_dconv_prep_pf_h &&
           o->ink2_kv_dconv_prep_pf_h
               ? o->ink2_kv_dconv_prep_pf_h(x_kv, dyn_k, dyn_v, prm, ring_k_in, ring_k_out, ring_v_in, ring_v_out,
                                            kc_dst, vc_dst, kvs_dst, S, KV, CK, vs_off, stk_off, stv_off, rk_off, rv_off,
                                            pb, cap, fc, qk_thr, eps)
               : 0;
}
static inline int cc_ink2_f32_to_f16(CcBuf *src_f32, CcBuf *dst_f16, size_t dst_h_off, size_t count) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_f32_to_f16) + sizeof o->ink2_f32_to_f16 &&
           o->ink2_f32_to_f16 ? o->ink2_f32_to_f16(src_f32, dst_f16, dst_h_off, count) : 0;
}
static inline int cc_ink2_prefill_moe_vm_scatter_sconv(CcBuf *vw_x, CcBuf *prm, CcBuf *ring_in, CcBuf *ring_out,
                                                       int win_idx, int n_w, int row_ofs_w, int w_off, int ring_off,
                                                       float fc, int host_fma) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_prefill_moe_vm_scatter_sconv) + sizeof o->ink2_prefill_moe_vm_scatter_sconv &&
           o->ink2_prefill_moe_vm_scatter_sconv
               ? o->ink2_prefill_moe_vm_scatter_sconv(vw_x, prm, ring_in, ring_out, win_idx, n_w, row_ofs_w, w_off, ring_off, fc, host_fma)
               : 0;
}
static inline int cc_ink2_relattn_qr_pf(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kc_new, CcBuf *vc_new, CcBuf *o,
                                        CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p,
                                        int qc_off, int rc_off, float qk_thr, float rel_thr) {
    const ColiCudaInk2ChainOps *o_ops = cc_ink2_ops();
    return o_ops && o_ops->size >= offsetof(ColiCudaInk2ChainOps, ink2_relattn_qr_pf) + sizeof o_ops->ink2_relattn_qr_pf &&
           o_ops->ink2_relattn_qr_pf
               ? o_ops->ink2_relattn_qr_pf(q, kc, vc, kc_new, vc_new, o, r, relp, tau, gate, p, qc_off, rc_off, qk_thr, rel_thr)
               : 0;
}
static inline int cc_ink2_qkrvag_f16x_ok(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                         ColiCudaTensor *tr, ColiCudaTensor *tag, int S) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_qkrvag_f16x_ok) + sizeof o->ink2_qkrvag_f16x_ok &&
           o->ink2_qkrvag_f16x_ok ? o->ink2_qkrvag_f16x_ok(tq, tk, tv, tr, tag, S) : 0;
}
static inline int cc_ink2_qkrvag_f16x_pf(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                         ColiCudaTensor *tr, ColiCudaTensor *tag,
                                         CcBuf *xhq, size_t xhq_h_off, CcBuf *xhk, size_t xhk_h_off, CcBuf *xhv, size_t xhv_h_off,
                                         CcBuf *yq, CcBuf *ykv, size_t vs_off, CcBuf *yr, CcBuf *ygt, int S) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_qkrvag_f16x_pf) + sizeof o->ink2_qkrvag_f16x_pf &&
           o->ink2_qkrvag_f16x_pf
               ? o->ink2_qkrvag_f16x_pf(tq, tk, tv, tr, tag, xhq, xhq_h_off, xhk, xhk_h_off, xhv, xhv_h_off, yq, ykv, vs_off, yr, ygt, S)
               : -1;
}
static inline int cc_ink2_q8_f16x_ok(ColiCudaTensor *t, int S) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_q8_f16x_ok) + sizeof o->ink2_q8_f16x_ok &&
           o->ink2_q8_f16x_ok ? o->ink2_q8_f16x_ok(t, S) : 0;
}
static inline int cc_ink2_q8_gemm_f16x_pf(ColiCudaTensor *t, CcBuf *xh, size_t xh_h_off, CcBuf *y, size_t yo, int S) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_q8_gemm_f16x_pf) + sizeof o->ink2_q8_gemm_f16x_pf &&
           o->ink2_q8_gemm_f16x_pf ? o->ink2_q8_gemm_f16x_pf(t, xh, xh_h_off, y, yo, S) : -1;
}
static inline int cc_ink2_relattn_qr_f16o_pf(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kc_new, CcBuf *vc_new, CcBuf *o,
                                             CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p,
                                             int qc_off, int rc_off, float qk_thr, float rel_thr, int o_is_f16) {
    const ColiCudaInk2ChainOps *o_ops = cc_ink2_ops();
    return o_ops && o_ops->size >= offsetof(ColiCudaInk2ChainOps, ink2_relattn_qr_f16o_pf) + sizeof o_ops->ink2_relattn_qr_f16o_pf &&
           o_ops->ink2_relattn_qr_f16o_pf
               ? o_ops->ink2_relattn_qr_f16o_pf(q, kc, vc, kc_new, vc_new, o, r, relp, tau, gate, p, qc_off, rc_off, qk_thr, rel_thr, o_is_f16)
               : 0;
}
static inline int cc_ink2_mix_norm_f16(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, CcBuf *h_out, size_t h_off, int h_clamp,
                                       const CcInk2Mix *pm, int nw_off, float norm_eps, float div_fc) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_mix_norm_f16) + sizeof o->ink2_mix_norm_f16 &&
           o->ink2_mix_norm_f16 ? o->ink2_mix_norm_f16(x, blk, prm, y, h_out, h_off, h_clamp, pm, nw_off, norm_eps, div_fc) : 0;
}
static inline int cc_ink2_mix_multi_norm_f16(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                             CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                                             const CcInk2MixMulti *pm, int nw0, int nw1, int nw2, float norm_eps) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_mix_multi_norm_f16) + sizeof o->ink2_mix_multi_norm_f16 &&
           o->ink2_mix_multi_norm_f16
               ? o->ink2_mix_multi_norm_f16(x, blk, prm, y0, y1, y2, h0, h0_off, h1, h1_off, h2, h2_off, h_clamp, pm, nw0, nw1, nw2, norm_eps)
               : 0;
}
static inline int cc_ink2_norm_multi_f16(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                         CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                                         const CcInk2NormMulti *p) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_norm_multi_f16) + sizeof o->ink2_norm_multi_f16 &&
           o->ink2_norm_multi_f16
               ? o->ink2_norm_multi_f16(x0, x1, x2, w, y0, y1, y2, h0, h0_off, h1, h1_off, h2, h2_off, h_clamp, p)
               : 0;
}
static inline int cc_ink2_discard_l2_3(CcBuf *b0, CcBuf *b1, CcBuf *b2, size_t bytes) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_discard_l2_3) + sizeof o->ink2_discard_l2_3 &&
           o->ink2_discard_l2_3 ? o->ink2_discard_l2_3(b0, b1, b2, bytes) : 0;
}
static inline int cc_ink2_norm_multi_r(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                       CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                                       CcBuf *r_out, int r_off, const CcInk2NormMulti *p) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_norm_multi_r) + sizeof o->ink2_norm_multi_r &&
           o->ink2_norm_multi_r
               ? o->ink2_norm_multi_r(x0, x1, x2, w, y0, y1, y2, h0, h0_off, h1, h1_off, h2, h2_off, h_clamp, r_out, r_off, p)
               : 0;
}
static inline int cc_ink2_f32_gemm_norm_pf(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *w_norm, int wn_off,
                                           CcBuf *r_norm, int rn_off, CcBuf *y, size_t yo, int S) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_f32_gemm_norm_pf) + sizeof o->ink2_f32_gemm_norm_pf &&
           o->ink2_f32_gemm_norm_pf
               ? o->ink2_f32_gemm_norm_pf(t, x, xo, w_norm, wn_off, r_norm, rn_off, y, yo, S)
               : -1;
}
static inline int cc_ink2_pf_router_fused(ColiCudaTensor *t_rt, CcBuf *x, size_t xo, CcBuf *w_norm, int wn_off,
                                          CcBuf *r_norm, int rn_off, CcBuf *prm, CcBuf *cnt_out,
                                          const CcInk2PfRouteWin *p, int disc_x) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_pf_router_fused) + sizeof o->ink2_pf_router_fused &&
           o->ink2_pf_router_fused
               ? o->ink2_pf_router_fused(t_rt, x, xo, w_norm, wn_off, r_norm, rn_off, prm, cnt_out, p, disc_x)
               : -1;
}
static inline int cc_ink2_f32_gemm_norm3_pf(ColiCudaTensor *const t[3], CcBuf *const x[3], CcBuf *w_norm,
                                            const int wn_off[3], CcBuf *r_norm, const int rn_off[3],
                                            CcBuf *const y[3], const size_t yo[3], int S) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_f32_gemm_norm3_pf) + sizeof o->ink2_f32_gemm_norm3_pf &&
           o->ink2_f32_gemm_norm3_pf
               ? o->ink2_f32_gemm_norm3_pf(t, x, w_norm, wn_off, r_norm, rn_off, y, yo, S)
               : -1;
}
static inline CcBuf *cc_ink2_vm_arena_view(CcBuf *view, size_t byte_off, size_t bytes) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_vm_arena_view) + sizeof o->ink2_vm_arena_view &&
           o->ink2_vm_arena_view ? o->ink2_vm_arena_view(view, byte_off, bytes) : NULL;
}
static inline int cc_ink2_relattn_batch_pf(CcBuf *q, CcBuf *o_buf, CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate,
                                           const CcRelAttn *p, const CcInk2RelAttnBatch *b,
                                           int qc_off, int rc_off, float qk_thr, float rel_thr, int o_is_f16) {
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_relattn_batch_pf) + sizeof o->ink2_relattn_batch_pf &&
           o->ink2_relattn_batch_pf
               ? o->ink2_relattn_batch_pf(q, o_buf, r, relp, tau, gate, p, b, qc_off, rc_off, qk_thr, rel_thr, o_is_f16)
               : 0;
}
#endif

#ifdef __cplusplus
}
#endif
#endif
