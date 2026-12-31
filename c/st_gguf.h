/* st_gguf.h -- a GGUF model as a safetensors index (st.h's shards).
 *
 * An engine that reads its checkpoint through st.h finds every tensor by the name the
 * original checkpoint gives it. For a folder tools/gguf_import.py wrote (gguf.json names the
 * GGUF), st_init_gguf opens the GGUF in place and lists its tensors under those names: the
 * inverse of llama.cpp's converter for the architecture (st_gguf_maps below). A fused expert
 * tensor [experts][rows][cols] becomes one entry per expert, each its contiguous slice of the
 * file, as the checkpoint has them. Shapes are row-major as safetensors gives them (ggml's ne
 * reversed). Dtypes: F32, F16, BF16, I32, I8 keep their st.h codes; a block-quantized tensor
 * (Q8_0, Q4_K, IQ2_XS, MXFP4, ...) gets ST_GGML_BASE + its ggml type, which the float readers
 * refuse and the engine computes with ggml_quants.h. No byte is copied or converted.
 *
 * The colibri container gguf_import --mode copy writes (colibri.layout expert-packed-v1: each
 * layer's routed experts in one tensor, an expert's gate | up | down in a 4 KiB-aligned slot)
 * reads the same way: every expert's three matrices are entries at their place in the slot.
 *
 * Opt-in: an engine defines ST_GGUF before including st.h; without it st.h is unchanged.
 * A GGUF tensor without a counterpart in the map keeps its GGUF name (less the map's strip
 * prefix, when it has one).
 *
 * A file without general.architecture (unsloth's Qwen-Image denoisers carry no metadata at
 * all) is read under the "arch" gguf.json names: the importer recognized it by its tensors. */
#ifndef ST_GGUF_H
#define ST_GGUF_H

#include "gguf.h"
#include <limits.h>

#define ST_GGML_BASE 32
static inline int st_is_ggml(int dtype) { return dtype >= ST_GGML_BASE; }
static inline int st_ggml_type(int dtype) { return dtype - ST_GGML_BASE; }
/* the ggml type of any dtype the ggml_quants.h kernels compute (the float ones too), or -1 */
static inline int st_ggml_type_any(int dtype) {
    if (dtype >= ST_GGML_BASE) return dtype - ST_GGML_BASE;
    return dtype == 2 ? GQ_F32 : dtype == 1 ? GQ_F16 : dtype == 0 ? GQ_BF16 : -1;
}

typedef struct { const char *gg, *hf; } st_gg_name;
typedef struct {
    const char *arch;
    const char *layer_fmt;          /* the checkpoint's layer prefix, "%d" = the layer */
    const st_gg_name *globals;      /* whole names */
    const st_gg_name *layer;        /* after "blk.N." -> after the layer prefix; a "%d" in hf = per expert,
                                     * "a+b" = the tensor's rows cut in equal parts, the first part a */
    const char *strip;              /* a prefix every GGUF name carries, dropped first (NULL: none) */
    const char *gg_layer;           /* the GGUF's layer prefix as sscanf reads it (NULL: "blk.%d.%n") */
} st_gg_map;

/* DeepSeek V4 (deepseek4): conversion/deepseek.py, DeepseekV4Model._map_dsv4_tensor_name. */
static const st_gg_name st_gg_dsv4_glob[] = {
    {"token_embd.weight", "embed.weight"}, {"output_norm.weight", "norm.weight"},
    {"output.weight", "head.weight"}, {"output_hc_fn.weight", "hc_head_fn"},
    {"output_hc_base.weight", "hc_head_base"}, {"output_hc_scale.weight", "hc_head_scale"},
    {NULL, NULL}};
static const st_gg_name st_gg_dsv4_layer[] = {
    {"hc_attn_fn.weight", "hc_attn_fn"}, {"hc_attn_base.weight", "hc_attn_base"},
    {"hc_attn_scale.weight", "hc_attn_scale"}, {"hc_ffn_fn.weight", "hc_ffn_fn"},
    {"hc_ffn_base.weight", "hc_ffn_base"}, {"hc_ffn_scale.weight", "hc_ffn_scale"},
    {"attn_sinks.weight", "attn.attn_sink"},
    {"attn_q_a.weight", "attn.wq_a.weight"}, {"attn_q_b.weight", "attn.wq_b.weight"},
    {"attn_q_a_norm.weight", "attn.q_norm.weight"},
    {"attn_kv.weight", "attn.wkv.weight"}, {"attn_kv_a_norm.weight", "attn.kv_norm.weight"},
    {"attn_output_a.weight", "attn.wo_a.weight"}, {"attn_output_b.weight", "attn.wo_b.weight"},
    {"attn_compressor_ape.weight", "attn.compressor.ape"},
    {"attn_compressor_kv.weight", "attn.compressor.wkv.weight"},
    {"attn_compressor_gate.weight", "attn.compressor.wgate.weight"},
    {"attn_compressor_norm.weight", "attn.compressor.norm.weight"},
    {"indexer.attn_q_b.weight", "attn.indexer.wq_b.weight"},
    {"indexer.proj.weight", "attn.indexer.weights_proj.weight"},
    {"indexer_compressor_ape.weight", "attn.indexer.compressor.ape"},
    {"indexer_compressor_kv.weight", "attn.indexer.compressor.wkv.weight"},
    {"indexer_compressor_gate.weight", "attn.indexer.compressor.wgate.weight"},
    {"indexer_compressor_norm.weight", "attn.indexer.compressor.norm.weight"},
    {"attn_norm.weight", "attn_norm.weight"}, {"ffn_norm.weight", "ffn_norm.weight"},
    {"ffn_gate_inp.weight", "ffn.gate.weight"}, {"exp_probs_b.bias", "ffn.gate.bias"},
    {"ffn_gate_tid2eid.weight", "ffn.gate.tid2eid"},
    {"ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight"},
    {"ffn_down_shexp.weight", "ffn.shared_experts.w2.weight"},
    {"ffn_up_shexp.weight", "ffn.shared_experts.w3.weight"},
    {"ffn_gate_exps.weight", "ffn.experts.%d.w1.weight"},
    {"ffn_down_exps.weight", "ffn.experts.%d.w2.weight"},
    {"ffn_up_exps.weight", "ffn.experts.%d.w3.weight"},
    {NULL, NULL}};

/* DeepSeek V4.1 (deepseek41, antirez's format): V4's names plus the engram's and the
 * router's second bias, under the names of DeepSeek's checkpoint, which deepseek_v41.c reads.
 * An engram table comes as one tensor of 264-byte rows (256 e4m3 then 8 e8m0), the
 * checkpoint's embed.weight and embed.scale side by side; the engine reads both forms.
 * The published deepseek41 GGUFs (K-quant and IQ types) have the same names, with
 * every engram table in one per_layer_token_embd of a ggml type and the engram's
 * q_weight * k_weight as one engram_gate. */
static const st_gg_name st_gg_dsv41_glob[] = {
    {"token_embd.weight", "embed.weight"}, {"output_norm.weight", "norm.weight"},
    {"output.weight", "head.weight"},
    {"per_layer_token_embd.weight", "engram.embed.weight"},   /* the published GGUFs': every engram table in one */
    {NULL, NULL}};
static const st_gg_name st_gg_dsv41_layer[] = {
    {"hc_attn_fn.weight", "hc_attn_fn"}, {"hc_attn_base.weight", "hc_attn_base"},
    {"hc_attn_scale.weight", "hc_attn_scale"}, {"hc_ffn_fn.weight", "hc_ffn_fn"},
    {"hc_ffn_base.weight", "hc_ffn_base"}, {"hc_ffn_scale.weight", "hc_ffn_scale"},
    {"attn_sinks.weight", "attn.attn_sink"},
    {"attn_q_a.weight", "attn.wq_a.weight"}, {"attn_q_b.weight", "attn.wq_b.weight"},
    {"attn_q_a_norm.weight", "attn.q_norm.weight"},
    {"attn_kv.weight", "attn.wkv.weight"}, {"attn_kv_a_norm.weight", "attn.kv_norm.weight"},
    {"attn_output_a.weight", "attn.wo_a.weight"}, {"attn_output_b.weight", "attn.wo_b.weight"},
    {"attn_compressor_kv.weight", "attn.compressor.wkv.weight"},
    {"attn_compressor_gate.weight", "attn.compressor.wgate.weight"},
    {"attn_compressor_norm.weight", "attn.compressor.norm.weight"},
    {"indexer.attn_k.weight", "attn.indexer.wk.weight"}, {"indexer.k_norm.weight", "attn.indexer.k_norm.weight"},
    {"indexer.attn_q_b.weight", "attn.indexer.wq_b.weight"},
    {"indexer.proj.weight", "attn.indexer.weights_proj.weight"},
    {"attn_norm.weight", "attn_norm.weight"}, {"ffn_norm.weight", "ffn_norm.weight"},
    {"ffn_gate_inp.weight", "ffn.gate.weight"}, {"exp_probs_b.bias", "ffn.gate.bias"},
    {"exp_probs_b_vl.bias", "ffn.gate.bias_vl"},
    {"ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight"},
    {"ffn_down_shexp.weight", "ffn.shared_experts.w2.weight"},
    {"ffn_up_shexp.weight", "ffn.shared_experts.w3.weight"},
    {"ffn_gate_exps.weight", "ffn.experts.%d.w1.weight"},
    {"ffn_down_exps.weight", "ffn.experts.%d.w2.weight"},
    {"ffn_up_exps.weight", "ffn.experts.%d.w3.weight"},
    {"engram_q_norm.weight", "engram.q_weight"}, {"engram_k_norm.weight", "engram.k_weight"},
    {"engram_kv.weight", "engram.wkv.weight"}, {"engram_embd.weight", "engram.embed.weight"},
    {"engram_gate.weight", "engram.q_weight|engram.gate"},   /* the published GGUFs': q_weight * k_weight */
    {NULL, NULL}};

/* DeepSeek V4.1's DSpark head, which the published files ship as a GGUF of its own (arch
 * dflash, gguf.json "dspark"): its stages are blk.<s> under V4.1's layer names, here
 * mtp.<s>.; its own tensors are the first stage's (fc, enc.output_norm) or the last's,
 * '@' standing for that stage's number. */
static const st_gg_name st_gg_dflash_glob[] = {
    {"fc.weight", "mtp.0.main_proj.weight"}, {"enc.output_norm.weight", "mtp.0.main_norm.weight"},
    {"output_norm.weight", "mtp.@.norm.weight"}, {"conf_proj.weight", "mtp.@.confidence_head.proj.weight"},
    {"markov_w1.weight", "mtp.@.markov_head.embed.weight"}, {"markov_w2.weight", "mtp.@.markov_head.head.weight"},
    {NULL, NULL}};

/* Kimi K3 (kimi-k3): under the names of Moonshot's checkpoint (text side), which kimi_k3.c
 * reads. Three come in another form than the checkpoint's, under names of their own the
 * engine takes in place of the checkpoint's: res_score is res_norm * res_proj (the engine's
 * attn_sw, mlp_sw, out_sw; verified on the released bytes), ssm_a is -exp(A_log), and MLA's
 * kv_b_proj is split per head into k_b (transposed, [heads][kv_lora][qk_nope]) and v_b. */
static const st_gg_name st_gg_k3_glob[] = {
    {"token_embd.weight", "model.embed_tokens.weight"}, {"output_norm.weight", "model.norm.weight"},
    {"output.weight", "lm_head.weight"}, {"output_res_score.weight", "model.output_attn_res_score.weight"},
    {NULL, NULL}};
static const st_gg_name st_gg_k3_layer[] = {
    {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"attn_res_score.weight", "self_attention_res_score.weight"}, {"ffn_res_score.weight", "mlp_res_score.weight"},
    /* KDA */
    {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_k.weight", "self_attn.k_proj.weight"},
    {"attn_v.weight", "self_attn.v_proj.weight"}, {"ssm_g.weight", "self_attn.g_proj.weight"},
    {"attn_output.weight", "self_attn.o_proj.weight"},
    {"ssm_conv1d_q.weight", "self_attn.q_conv1d.weight"}, {"ssm_conv1d_k.weight", "self_attn.k_conv1d.weight"},
    {"ssm_conv1d_v.weight", "self_attn.v_conv1d.weight"},
    {"ssm_f_a.weight", "self_attn.f_a_proj.weight"}, {"ssm_f_b.weight", "self_attn.f_b_proj.weight"},
    {"ssm_beta.weight", "self_attn.b_proj.weight"}, {"ssm_dt.bias", "self_attn.dt_bias"},
    {"ssm_norm.weight", "self_attn.o_norm.weight"}, {"ssm_a", "self_attn.ssm_a"},
    /* MLA (attn_output and attn_gate as the KDA's o_proj and g_proj) */
    {"attn_q_a.weight", "self_attn.q_a_proj.weight"}, {"attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight"},
    {"attn_q_b.weight", "self_attn.q_b_proj.weight"}, {"attn_kv_a_mqa.weight", "self_attn.kv_a_proj_with_mqa.weight"},
    {"attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight"}, {"attn_gate.weight", "self_attn.g_proj.weight"},
    {"attn_k_b.weight", "self_attn.k_b.weight"}, {"attn_v_b.weight", "self_attn.v_b.weight"},
    /* the MoE: the router, the latent, the shared experts, the routed ones (w1 gate, w3 up, w2 down) */
    {"ffn_gate_inp.weight", "block_sparse_moe.gate.weight"}, {"exp_probs_b.bias", "block_sparse_moe.gate.e_score_correction_bias"},
    {"ffn_routed_norm.weight", "block_sparse_moe.routed_expert_norm.weight"},
    {"ffn_routed_down.weight", "block_sparse_moe.routed_expert_down_proj.weight"},
    {"ffn_routed_up.weight", "block_sparse_moe.routed_expert_up_proj.weight"},
    {"ffn_gate_shexp.weight", "block_sparse_moe.shared_experts.gate_proj.weight"},
    {"ffn_up_shexp.weight", "block_sparse_moe.shared_experts.up_proj.weight"},
    {"ffn_down_shexp.weight", "block_sparse_moe.shared_experts.down_proj.weight"},
    {"ffn_gate_exps.weight", "block_sparse_moe.experts.%d.w1.weight"},
    {"ffn_up_exps.weight", "block_sparse_moe.experts.%d.w3.weight"},
    {"ffn_down_exps.weight", "block_sparse_moe.experts.%d.w2.weight"},
    /* the dense first layer */
    {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"},
    {"ffn_down.weight", "mlp.down_proj.weight"},
    {NULL, NULL}};

/* Inkling (inkling): conversion/inkling.py of llama.cpp's PR (TML checkpoint names), here
 * under the names of transformers' port, which inkling.c reads. The port keeps gate and up
 * of a routed expert in one tensor (gate_up_proj, gate rows then up rows); the GGUF has them
 * apart, so they come per expert as mlp.experts.<e>.gate_proj / up_proj / down_proj.
 * ffn_gscale is a dense layer's mlp.global_scale and a sparse one's mlp.gate.global_scale:
 * both names (one tensor, the layer's kind decides which is read). */
static const st_gg_name st_gg_ink_glob[] = {
    {"token_embd.weight", "model.embed_tokens.weight"}, {"token_embd_norm.weight", "model.embed_norm.weight"},
    {"output_norm.weight", "model.norm.weight"}, {"output.weight", "lm_head.weight"},
    {NULL, NULL}};
static const st_gg_name st_gg_ink_layer[] = {
    {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_k.weight", "self_attn.k_proj.weight"},
    {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_output.weight", "self_attn.o_proj.weight"},
    {"attn_r.weight", "self_attn.r_proj.weight"},
    {"attn_q_norm.weight", "self_attn.q_norm.weight"}, {"attn_k_norm.weight", "self_attn.k_norm.weight"},
    {"attn_rel_proj.weight", "self_attn.rel_logits_proj.proj"},
    {"shortconv_k.weight", "self_attn.k_sconv.conv1d.weight"}, {"shortconv_v.weight", "self_attn.v_sconv.conv1d.weight"},
    {"shortconv_attn.weight", "attn_sconv.conv1d.weight"}, {"shortconv_mlp.weight", "mlp_sconv.conv1d.weight"},
    {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"},
    {"ffn_down.weight", "mlp.down_proj.weight"},
    {"ffn_gscale.weight", "mlp.global_scale|mlp.gate.global_scale"},
    {"ffn_gate_inp.weight", "mlp.gate.weight"}, {"exp_probs_b.bias", "mlp.gate.e_score_correction_bias"},
    {"ffn_gate_shexp.weight", "mlp.shared_experts.gate_proj"}, {"ffn_up_shexp.weight", "mlp.shared_experts.up_proj"},
    {"ffn_down_shexp.weight", "mlp.shared_experts.down_proj"},
    {"ffn_gate_exps.weight", "mlp.experts.%d.gate_proj"}, {"ffn_up_exps.weight", "mlp.experts.%d.up_proj"},
    {"ffn_down_exps.weight", "mlp.experts.%d.down_proj"},
    {NULL, NULL}};

/* Inkling-2 (inkling2): under the checkpoint's own names (model.llm.*), which inkling2.h reads.
 * The GGUF folds two things the checkpoint keeps apart, and inkling2.h unfolds them on load: the
 * short convolutions carry their residual and their 1/sqrt(K + 1) (a global layer's static taps,
 * in convolution order, and its dynamic projection 1/sqrt(2K + 1)), and the routed experts of the
 * NVFP4 layers are stored without their global scale, which comes as one F32 per expert
 * (ffn_*_exps.scale, amax / (448 * 6)). A layer's attention-residual queries, the checkpoint's
 * model.llm.attn_res.attn_queries.(i-1) and mlp_queries.i, come under the layer's prefix. */
static const st_gg_name st_gg_ink2_glob[] = {
    {"token_embd.weight", "model.llm.embed.weight"}, {"token_embd_norm.weight", "model.llm.embed_norm.weight"},
    {"output_norm.weight", "model.llm.norm.weight"}, {"output.weight", "model.llm.unembed.weight"},
    {"output_res_score.weight", "model.llm.attn_res.output_query"},
    /* llama.cpp's later inkling2 names (unsloth's Inkling-2-Mini files) and Inkling-2-Mini's loop */
    {"output_res_query.weight", "model.llm.attn_res.output_query"},
    {"loop_res_query.weight", "model.llm.middle_cycle_cross_pass_queries"},
    {"loop_kv_res_query.weight", "model.llm.middle_cycle_cross_pass_kv_queries"},
    {NULL, NULL}};
/* Two generations of names. The first (Inkling-2-Small's files) folds the short convolutions as
 * above. The later one (Inkling-2-Mini's) keeps them as the checkpoint has them, but for a global
 * layer's static taps, in convolution order ([C, K], k_sconv.ggufn: inkling2.h tells the two
 * kinds of layer apart), and holds the relative bias transposed ([ext, d_rel], .gguf_t), and an
 * expert's gate and up rows in one tensor, the gate's first ("a+b" per expert); checked against
 * the official checkpoint, the NVFP4 blocks byte for byte. */
static const st_gg_name st_gg_ink2_layer[] = {
    {"attn_norm.weight", "attn_norm.weight"}, {"ffn_norm.weight", "mlp_norm.weight"},
    {"attn_q_in_norm.weight", "q_input_norm.weight"}, {"attn_k_in_norm.weight", "k_input_norm.weight"},
    {"attn_v_in_norm.weight", "v_input_norm.weight"},
    {"attn_q.weight", "attn.wq_du.weight"}, {"attn_k.weight", "attn.wk_dv.weight"},
    {"attn_v.weight", "attn.wv_dv.weight"}, {"attn_r.weight", "attn.wr_du.weight"},
    {"attn_output.weight", "attn.wo_ud.weight"}, {"attn_gate.weight", "attn.gate_attn.weight"},
    {"attn_sink_proj.weight", "attn.attn_sink_proj.weight"},
    {"attn_q_clip.weight", "attn.q_l2_clip.scale"}, {"attn_r_clip.weight", "attn.rel_l2_clip.scale"},
    {"attn_rel_proj.weight", "attn.rel_logits_proj.proj"},
    {"shortconv_k.weight", "attn.k_sconv.gguf"}, {"shortconv_v.weight", "attn.v_sconv.gguf"},
    {"shortconv_k_dyn.weight", "attn.k_sconv.gguf_dyn"}, {"shortconv_v_dyn.weight", "attn.v_sconv.gguf_dyn"},
    {"shortconv_attn.weight", "attn_sconv.gguf"}, {"shortconv_mlp.weight", "mlp_sconv.gguf"},
    {"attn_res_score.weight", "attn_res.attn_query"}, {"ffn_res_score.weight", "attn_res.mlp_query"},
    {"ffn_gate_inp.weight", "mlp.gate.weight"}, {"exp_probs_b.bias", "mlp.gate.bias"},
    {"ffn_gate_exps.weight", "mlp.experts.%d.gate_proj"}, {"ffn_up_exps.weight", "mlp.experts.%d.up_proj"},
    {"ffn_down_exps.weight", "mlp.experts.%d.down_proj"},
    {"ffn_gate_exps.scale", "mlp.experts.gate_scale"}, {"ffn_up_exps.scale", "mlp.experts.up_scale"},
    {"ffn_down_exps.scale", "mlp.experts.down_scale"},
    {"attn_q_inp_norm.weight", "q_input_norm.weight"}, {"attn_k_inp_norm.weight", "k_input_norm.weight"},
    {"attn_v_inp_norm.weight", "v_input_norm.weight"},
    {"attn_rel.weight", "attn.wr_du.weight"}, {"attn_rel_clip.weight", "attn.rel_l2_clip.scale"},
    {"attn_rel_bias.weight", "attn.rel_logits_proj.gguf_t"},
    {"attn_k_conv.weight", "attn.k_sconv.ggufn"}, {"attn_v_conv.weight", "attn.v_sconv.ggufn"},
    {"attn_k_conv_proj.weight", "attn.k_sconv.weight_proj"}, {"attn_v_conv_proj.weight", "attn.v_sconv.weight_proj"},
    {"attn_post_conv.weight", "attn_sconv.weight"}, {"ffn_post_conv.weight", "mlp_sconv.weight"},
    {"attn_res_query.weight", "attn_res.attn_query"}, {"ffn_res_query.weight", "attn_res.mlp_query"},
    {"ffn_gate_up_exps.weight", "mlp.experts.%d.gate_proj+mlp.experts.%d.up_proj"},
    {"ffn_gate_up_exps.scale", "mlp.experts.gate_scale|mlp.experts.up_scale"},
    {"loop_attn_down.weight", "controllers.attn.down_weight"}, {"loop_attn_forget.weight", "controllers.attn.forget_weight"},
    {"loop_attn_gain.weight", "controllers.attn.gain_weight"},
    {"loop_k_down.weight", "controllers.k.down_weight"}, {"loop_k_forget.weight", "controllers.k.forget_weight"},
    {"loop_k_gain.weight", "controllers.k.gain_weight"},
    {"loop_v_down.weight", "controllers.v.down_weight"}, {"loop_v_forget.weight", "controllers.v.forget_weight"},
    {"loop_v_gain.weight", "controllers.v.gain_weight"},
    {"loop_mlp_down.weight", "controllers.mlp.down_weight"}, {"loop_mlp_forget.weight", "controllers.mlp.forget_weight"},
    {"loop_mlp_gain.weight", "controllers.mlp.gain_weight"},
    /* mainline llama.cpp's inkling2_loop (unsloth's Mainline_Support files): the same gates as
     * loop_{q,k,v,ffn}_ctrl_* (the checkpoint's attn, k, v and mlp, matched byte for byte), and a
     * loop layer's four message queries in one [4, D] tensor, [q, k, v, mlp] as inkling.c lays the
     * checkpoint's middle_cycle_cross_pass_(kv_)queries out */
    {"loop_q_ctrl_down.weight", "controllers.attn.down_weight"}, {"loop_q_ctrl_forget.weight", "controllers.attn.forget_weight"},
    {"loop_q_ctrl_gain.weight", "controllers.attn.gain_weight"},
    {"loop_k_ctrl_down.weight", "controllers.k.down_weight"}, {"loop_k_ctrl_forget.weight", "controllers.k.forget_weight"},
    {"loop_k_ctrl_gain.weight", "controllers.k.gain_weight"},
    {"loop_v_ctrl_down.weight", "controllers.v.down_weight"}, {"loop_v_ctrl_forget.weight", "controllers.v.forget_weight"},
    {"loop_v_ctrl_gain.weight", "controllers.v.gain_weight"},
    {"loop_ffn_ctrl_down.weight", "controllers.mlp.down_weight"}, {"loop_ffn_ctrl_forget.weight", "controllers.mlp.forget_weight"},
    {"loop_ffn_ctrl_gain.weight", "controllers.mlp.gain_weight"},
    {"loop_msg_query.weight", "loop_msg_query"},
    {NULL, NULL}};
/* Inkling-2's vision tower from its own GGUF (unsloth's mmproj-*.gguf: architecture clip,
 * projector inkling2, gguf.json "mmproj"), under the checkpoint's model.visual.* names. The same
 * values as the checkpoint's but for the patch embedding, which the file keeps as a convolution
 * [D][3][P][P]: it comes as patch_embedding.weight.gguf, and inkling2_vision.h takes its pixels
 * in the checkpoint's order (rows, columns, channels). */
static const st_gg_name st_gg_ink2v_glob[] = {
    {"v.class_embd", "model.visual.backbone.embeddings.class_embedding"},
    {"v.class_pos_embd", "model.visual.backbone.embeddings.cls_position_embedding"},
    {"v.patch_embd.weight", "model.visual.backbone.embeddings.patch_embedding.weight.gguf"},
    {"v.position_embd.weight", "model.visual.backbone.embeddings.position_embedding"},
    {"v.pre_ln.weight", "model.visual.backbone.ln_pre.weight"}, {"v.pre_ln.bias", "model.visual.backbone.ln_pre.bias"},
    {"mm.up.weight", "model.visual.proj_in.weight"}, {"mm.down.weight", "model.visual.proj_out.weight"},
    /* the later names (Inkling-2-Mini's mmproj, projector inkling2v) */
    {"v.class_position_embd.weight", "model.visual.backbone.embeddings.cls_position_embedding"},
    {"mm.1.weight", "model.visual.proj_in.weight"}, {"mm.2.weight", "model.visual.proj_out.weight"},
    {NULL, NULL}};
static const st_gg_name st_gg_ink2v_layer[] = {
    {"ln1.weight", "ln_1.weight"}, {"ln1.bias", "ln_1.bias"}, {"ln2.weight", "ln_2.weight"}, {"ln2.bias", "ln_2.bias"},
    {"ls1.weight", "ls_1.gamma"}, {"ls2.weight", "ls_2.gamma"},
    {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_q.bias", "self_attn.q_proj.bias"},
    {"attn_k.weight", "self_attn.k_proj.weight"}, {"attn_k.bias", "self_attn.k_proj.bias"},
    {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_v.bias", "self_attn.v_proj.bias"},
    {"attn_out.weight", "self_attn.out_proj.weight"}, {"attn_out.bias", "self_attn.out_proj.bias"},
    {"ffn_up.weight", "mlp.c_fc.weight"}, {"ffn_up.bias", "mlp.c_fc.bias"},
    {"ffn_down.weight", "mlp.c_proj.weight"}, {"ffn_down.bias", "mlp.c_proj.bias"},
    {NULL, NULL}};

/* GLM-5.3-Flash (glm5-next): conversion/glm.py Glm5NextModel. MLA's kv_b comes split the way
 * glm53.c absorbs it (k_b = W_k^T per head, v_b = W_v); KDA's A_log comes as ssm_a = -exp(A_log);
 * glm53.c reads both forms. */
static const st_gg_name st_gg_g5n_glob[] = {
    {"token_embd.weight", "model.language_model.embed_tokens.weight"},
    {"output_norm.weight", "model.language_model.norm.weight"}, {"output.weight", "lm_head.weight"},
    {NULL, NULL}};
static const st_gg_name st_gg_g5n_layer[] = {
    {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"hc_attn_fn.weight", "hc_attn_fn"}, {"hc_attn_base.weight", "hc_attn_base"}, {"hc_attn_scale.weight", "hc_attn_scale"},
    {"hc_ffn_fn.weight", "hc_ffn_fn"}, {"hc_ffn_base.weight", "hc_ffn_base"}, {"hc_ffn_scale.weight", "hc_ffn_scale"},
    {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_k.weight", "self_attn.k_proj.weight"},
    {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_output.weight", "self_attn.o_proj.weight"},
    {"ssm_g_a.weight", "self_attn.g_a_proj.weight"}, {"ssm_g_b.weight", "self_attn.g_b_proj.weight"},
    {"ssm_f_a.weight", "self_attn.f_a_proj.weight"}, {"ssm_f_b.weight", "self_attn.f_b_proj.weight"},
    {"ssm_beta.weight", "self_attn.b_proj.weight"},
    {"ssm_conv1d_q.weight", "self_attn.q_conv1d.weight"}, {"ssm_conv1d_k.weight", "self_attn.k_conv1d.weight"},
    {"ssm_conv1d_v.weight", "self_attn.v_conv1d.weight"},
    {"ssm_dt.bias", "self_attn.dt_bias"}, {"ssm_a", "self_attn.ssm_a"}, {"ssm_norm.weight", "self_attn.o_norm.weight"},
    {"attn_q_a.weight", "self_attn.q_a_proj.weight"}, {"attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight"},
    {"attn_q_b.weight", "self_attn.q_b_proj.weight"}, {"attn_kv_a_mqa.weight", "self_attn.kv_a_proj_with_mqa.weight"},
    {"attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight"},
    {"attn_k_b.weight", "self_attn.k_b_proj.weight"}, {"attn_v_b.weight", "self_attn.v_b_proj.weight"},
    {"indexer.attn_q_b.weight", "self_attn.indexer.wq_b.weight"}, {"indexer.attn_k.weight", "self_attn.indexer.wk.weight"},
    {"indexer.proj.weight", "self_attn.indexer.weights_proj.weight"},
    {"indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"}, {"indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"},
    {"indexer_compressor_ape.weight", "self_attn.indexer.index_kpool_compress_ape"},
    {"indexer_compressor_gate.weight", "self_attn.indexer.index_kpool_compress_gate"},
    {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"}, {"ffn_down.weight", "mlp.down_proj.weight"},
    {"ffn_gate_inp.weight", "mlp.gate.weight"}, {"exp_probs_b.bias", "mlp.gate.e_score_correction_bias"},
    {"ffn_gate_shexp.weight", "mlp.shared_experts.gate_proj.weight"}, {"ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight"},
    {"ffn_down_shexp.weight", "mlp.shared_experts.down_proj.weight"},
    {"ffn_gate_exps.weight", "mlp.experts.%d.gate_proj.weight"}, {"ffn_up_exps.weight", "mlp.experts.%d.up_proj.weight"},
    {"ffn_down_exps.weight", "mlp.experts.%d.down_proj.weight"},
    {"nextn.eh_proj.weight", "eh_proj.weight"}, {"nextn.enorm.weight", "enorm.weight"}, {"nextn.hnorm.weight", "hnorm.weight"},
    {"nextn.shared_head_norm.weight", "shared_head.norm.weight"},
    {NULL, NULL}};

/* GLM-5.2 / GLM-5.3 (glm-dsa): conversion/glm.py GlmMoeDsaModel, DeepSeek V2's layout. MLA's
 * kv_b comes split, k_b = W_k transposed per head and v_b = W_v, under their own names; colibri.c
 * puts kv_b_proj back from them. The NextN block is the last layer, as in the checkpoint. */
static const st_gg_name st_gg_gdsa_glob[] = {
    {"token_embd.weight", "model.embed_tokens.weight"}, {"output_norm.weight", "model.norm.weight"},
    {"output.weight", "lm_head.weight"},
    {NULL, NULL}};
static const st_gg_name st_gg_gdsa_layer[] = {
    {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"attn_q_a.weight", "self_attn.q_a_proj.weight"}, {"attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight"},
    {"attn_q_b.weight", "self_attn.q_b_proj.weight"}, {"attn_kv_a_mqa.weight", "self_attn.kv_a_proj_with_mqa.weight"},
    {"attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight"},
    {"attn_k_b.weight", "self_attn.k_b_proj.weight"}, {"attn_v_b.weight", "self_attn.v_b_proj.weight"},
    {"attn_output.weight", "self_attn.o_proj.weight"},
    {"indexer.attn_q_b.weight", "self_attn.indexer.wq_b.weight"}, {"indexer.attn_k.weight", "self_attn.indexer.wk.weight"},
    {"indexer.proj.weight", "self_attn.indexer.weights_proj.weight"},
    {"indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"}, {"indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"},
    {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"}, {"ffn_down.weight", "mlp.down_proj.weight"},
    {"ffn_gate_inp.weight", "mlp.gate.weight"}, {"exp_probs_b.bias", "mlp.gate.e_score_correction_bias"},
    {"ffn_gate_shexp.weight", "mlp.shared_experts.gate_proj.weight"}, {"ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight"},
    {"ffn_down_shexp.weight", "mlp.shared_experts.down_proj.weight"},
    {"ffn_gate_exps.weight", "mlp.experts.%d.gate_proj.weight"}, {"ffn_up_exps.weight", "mlp.experts.%d.up_proj.weight"},
    {"ffn_down_exps.weight", "mlp.experts.%d.down_proj.weight"},
    {"nextn.eh_proj.weight", "eh_proj.weight"}, {"nextn.enorm.weight", "enorm.weight"}, {"nextn.hnorm.weight", "hnorm.weight"},
    {"nextn.shared_head_norm.weight", "shared_head.norm.weight"},
    {NULL, NULL}};

/* Mistral-Large-4 (mistral-large4): GLM-5.2's names where the tensor is the same (MLA's k_b and
 * v_b split, the indexer, the experts), the query straight from the input (no LoRA), the
 * softmax scalings (SSMax: attn_ssmax, indexer.ssmax), the indexer's input LayerNorm and the
 * rope's frequency factors (exp(-alpha), the learned LeRoPE alpha) under names of their own. A
 * layer reading another's KV latent has no kv_a. */
static const st_gg_name st_gg_ml4_glob[] = {
    {"token_embd.weight", "model.embed_tokens.weight"}, {"output_norm.weight", "model.norm.weight"},
    {"output.weight", "lm_head.weight"}, {"rope_freqs.weight", "model.rotary_emb.freq_factors"},
    {NULL, NULL}};
static const st_gg_name st_gg_ml4_layer[] = {
    {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_kv_a_mqa.weight", "self_attn.kv_a_proj_with_mqa.weight"},
    {"attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight"},
    {"attn_k_b.weight", "self_attn.k_b_proj.weight"}, {"attn_v_b.weight", "self_attn.v_b_proj.weight"},
    {"attn_output.weight", "self_attn.o_proj.weight"},
    {"attn_ssmax.weight", "self_attn.softmax_scaling.scale"}, {"attn_ssmax.bias", "self_attn.softmax_scaling.bias"},
    {"indexer.attn_q_b.weight", "self_attn.indexer.wq_b.weight"}, {"indexer.attn_k.weight", "self_attn.indexer.wk.weight"},
    {"indexer.proj.weight", "self_attn.indexer.weights_proj.weight"},
    {"indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"}, {"indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"},
    {"indexer.q_norm.weight", "self_attn.indexer.q_input_norm.weight"}, {"indexer.q_norm.bias", "self_attn.indexer.q_input_norm.bias"},
    {"indexer.ssmax.weight", "self_attn.indexer.softmax_scaling.scale"}, {"indexer.ssmax.bias", "self_attn.indexer.softmax_scaling.bias"},
    {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"}, {"ffn_down.weight", "mlp.down_proj.weight"},
    {"ffn_gate_inp.weight", "mlp.gate.weight"},
    {"ffn_gate_shexp.weight", "mlp.shared_experts.gate_proj.weight"}, {"ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight"},
    {"ffn_down_shexp.weight", "mlp.shared_experts.down_proj.weight"},
    {"ffn_gate_exps.weight", "mlp.experts.%d.gate_proj.weight"}, {"ffn_up_exps.weight", "mlp.experts.%d.up_proj.weight"},
    {"ffn_down_exps.weight", "mlp.experts.%d.down_proj.weight"},
    {NULL, NULL}};

/* MiMo-V2 (mimo2): conversion/mimo.py MimoV2Model. qkv_proj comes as one [Q|K|V] (the release
 * pre-shards it; the converter regroups it), the dense matrices dequantized; the NextN blocks
 * past the model's layers keep their GGUF names (mimo.c does not read them). */
static const st_gg_name st_gg_mimo_glob[] = {
    {"token_embd.weight", "model.embed_tokens.weight"}, {"output_norm.weight", "model.norm.weight"},
    {"output.weight", "lm_head.weight"},
    {NULL, NULL}};
static const st_gg_name st_gg_mimo_layer[] = {
    {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"attn_qkv.weight", "self_attn.qkv_proj.weight"}, {"attn_output.weight", "self_attn.o_proj.weight"},
    {"attn_sinks.weight", "self_attn.attention_sink_bias"},
    {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"}, {"ffn_down.weight", "mlp.down_proj.weight"},
    {"ffn_gate_inp.weight", "mlp.gate.weight"}, {"exp_probs_b.bias", "mlp.gate.e_score_correction_bias"},
    {"ffn_gate_exps.weight", "mlp.experts.%d.gate_proj.weight"}, {"ffn_up_exps.weight", "mlp.experts.%d.up_proj.weight"},
    {"ffn_down_exps.weight", "mlp.experts.%d.down_proj.weight"},
    /* the MTP layers (blk.<L + j> of the mtp-*.gguf beside the model, gguf.json "mtp") */
    {"nextn.eh_proj.weight", "eh_proj.weight"}, {"nextn.enorm.weight", "enorm.weight"},
    {"nextn.hnorm.weight", "hnorm.weight"}, {"layer_output_norm.weight", "final_layernorm.weight"},
    {NULL, NULL}};
/* the MTP file's layers alone: its embedding and head are the model's (the engine reads the model's) */
static const st_gg_name st_gg_none_glob[] = {{NULL, NULL}};

/* Amazon Ergo (ergo): llama.cpp's names, as the release names them (ergo.c reads the release).
 * Two matrices keep the GGUF's orientation under names of their own: the router [E, H] (the
 * release's gate_kernel is [H, E]) and the shared expert's [out, in] (the release's (in, out)).
 * The routed experts per expert, the [E][rows][cols] tensors split. */
static const st_gg_name st_gg_ergo_glob[] = {
    {"token_embd.weight", "tok_embeddings.weight"}, {"output_norm.weight", "norm.weight"},
    {"output.weight", "output.weight"},
    {NULL, NULL}};
static const st_gg_name st_gg_ergo_layer[] = {
    {"attn_norm.weight", "attention_norm.weight"}, {"attn_qkv.weight", "attention.wqkv.weight"},
    {"attn_output.weight", "attention.wo.weight"},
    {"attn_q_norm.weight", "attention.q_norm.weight"}, {"attn_k_norm.weight", "attention.k_norm.weight"},
    {"post_attention_norm.weight", "post_attention_norm.weight"}, {"attn_resid_scale.weight", "post_attention_residual.scale"},
    {"ffn_norm.weight", "ffn_norm.weight"}, {"post_ffw_norm.weight", "post_ffn_norm.weight"},
    {"ffn_resid_scale.weight", "post_ffn_residual.scale"},
    {"ffn_up.weight", "feed_forward.up.weight"}, {"ffn_down.weight", "feed_forward.down.weight"},
    {"ffn_gate_inp.weight", "feed_forward.router.weight"}, {"exp_probs_b.bias", "feed_forward.router_bias"},
    {"ffn_post_exp_norm.weight", "feed_forward.expert_output_norm.scale"},
    {"ffn_up_shexp.weight", "feed_forward.shared_up.weight"}, {"ffn_down_shexp.weight", "feed_forward.shared_down.weight"},
    {"ffn_post_shexp_norm.weight", "feed_forward.shared_expert_output_norm.scale"},
    {"ffn_up_exps.weight", "feed_forward.experts.%d.up"}, {"ffn_down_exps.weight", "feed_forward.experts.%d.down"},
    /* antirez's DwarfStar GGUF (antirez/ergo-gguf): the same tensors under names of its own, the
     * matrices in the same orientation (the shared up's rows the release's columns, the router's
     * too: checked against the release's bytes, layer 1) and the residual gates as released,
     * not folded (layer 1's attention gate bit for bit) */
    {"post_attn_norm.weight", "post_attention_norm.weight"}, {"attn_residual.weight", "post_attention_residual.scale"},
    {"post_ffn_norm.weight", "post_ffn_norm.weight"}, {"ffn_residual.weight", "post_ffn_residual.scale"},
    {"exp_probs_b.weight", "feed_forward.router_bias"},
    {"ffn_exp_norm.weight", "feed_forward.expert_output_norm.scale"},
    {"ffn_shexp_norm.weight", "feed_forward.shared_expert_output_norm.scale"},
    {NULL, NULL}};

/* OLMoE (olmoe): conversion/olmo.py OlmoeModel, the checkpoint's names; q and k as the
 * checkpoint has them (no rotary permutation). */
static const st_gg_name st_gg_olmoe_glob[] = {
    {"token_embd.weight", "model.embed_tokens.weight"}, {"output_norm.weight", "model.norm.weight"},
    {"output.weight", "lm_head.weight"},
    {NULL, NULL}};
static const st_gg_name st_gg_olmoe_layer[] = {
    {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_k.weight", "self_attn.k_proj.weight"},
    {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_output.weight", "self_attn.o_proj.weight"},
    {"attn_q_norm.weight", "self_attn.q_norm.weight"}, {"attn_k_norm.weight", "self_attn.k_norm.weight"},
    {"ffn_gate_inp.weight", "mlp.gate.weight"},
    {"ffn_gate_exps.weight", "mlp.experts.%d.gate_proj.weight"}, {"ffn_up_exps.weight", "mlp.experts.%d.up_proj.weight"},
    {"ffn_down_exps.weight", "mlp.experts.%d.down_proj.weight"},
    {NULL, NULL}};

/* Qwen-Image-2.1's denoiser (qwen_image): unsloth's GGUFs keep the diffusers checkpoint's names
 * under "model.diffusion_model.", as ComfyUI loads them, with one tensor of their own: each
 * block's img_mlp.gate_up [2 * mlp][dim], the rows of gate_layer then those of proj (checked on
 * the F16 file against the checkpoint: proj's rows bit for bit, gate_layer's to the bf16 -> f16
 * rounding). Every other name is the checkpoint's as it is. */
static const st_gg_name st_gg_qimg_glob[] = {{NULL, NULL}};
static const st_gg_name st_gg_qimg_layer[] = {
    {"img_mlp.gate_up.weight", "img_mlp.gate_layer.weight+img_mlp.proj.weight"},
    {NULL, NULL}};

/* Qwen3-VL's language model (qwen3vl), as Qwen-Image-2.1's text encoder reads it: the
 * checkpoint's model.language_model names (the file of Qwen3-VL-8B-Instruct, whose language
 * model is Qwen-Image-2.1's text encoder byte for byte). q and k as the checkpoint has them
 * (the converter permutes nothing for Qwen3: checked on the BF16 file, byte for byte). */
static const st_gg_name st_gg_q3vl_glob[] = {
    {"token_embd.weight", "model.language_model.embed_tokens.weight"},
    {"output_norm.weight", "model.language_model.norm.weight"}, {"output.weight", "lm_head.weight"},
    {NULL, NULL}};
static const st_gg_name st_gg_q3vl_layer[] = {
    {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_k.weight", "self_attn.k_proj.weight"},
    {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_output.weight", "self_attn.o_proj.weight"},
    {"attn_q_norm.weight", "self_attn.q_norm.weight"}, {"attn_k_norm.weight", "self_attn.k_norm.weight"},
    {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"},
    {"ffn_down.weight", "mlp.down_proj.weight"},
    {NULL, NULL}};

/* Tencent Hy4-Flash (hy_v4_flash): iHC + hybrid Gated-MLA/DSA + SWA + Engram + LatentMoE.
 * Both sparse and sliding-window layers share the same MLA latent geometry (split k_b and v_b);
 * optional NextN/MTP blocks past num_hidden_layers keep their tensors cleanly mapped. */
static const st_gg_name st_gg_hy4_glob[] = {
    {"token_embd.weight", "model.embed_tokens.weight"}, {"output_norm.weight", "model.norm.weight"},
    {"output.weight", "lm_head.weight"},
    {"output_hc_fn.weight", "model.hc_head_fn"}, {"output_hc_base.weight", "model.hc_head_base"},
    {"output_hc_scale.weight", "model.hc_head_scale"},
    {"per_layer_token_embd.weight", "engram.embed.weight"},
    {NULL, NULL}};
static const st_gg_name st_gg_hy4_layer[] = {
    {"attn_norm.weight", "input_layernorm.weight"}, {"attn_post_norm.weight", "post_proj_norm.weight"},
    {"post_attention_norm.weight", "post_proj_norm.weight"},
    {"ffn_norm.weight", "post_attention_layernorm.weight"}, {"ffn_post_norm.weight", "post_fc2_norm.weight"},
    {"post_ffw_norm.weight", "post_fc2_norm.weight"},
    {"hc_attn_fn.weight", "hc_attn_fn"}, {"hc_attn_base.weight", "hc_attn_base"}, {"hc_attn_scale.weight", "hc_attn_scale"},
    {"hc_ffn_fn.weight", "hc_ffn_fn"}, {"hc_ffn_base.weight", "hc_ffn_base"}, {"hc_ffn_scale.weight", "hc_ffn_scale"},
    {"attn_sinks.weight", "self_attn.learnable_sink_param"},
    {"attn_q_a.weight", "self_attn.q_a_proj.weight"}, {"attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight"},
    {"attn_q_b.weight", "self_attn.q_b_proj.weight"},
    {"attn_kv_a_mqa.weight", "self_attn.kv_a_proj_with_mqa.weight"}, {"attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight"},
    {"attn_k_b.weight", "self_attn.k_b_proj.weight"}, {"attn_v_b.weight", "self_attn.v_b_proj.weight"},
    {"attn_output.weight", "self_attn.o_proj.weight"}, {"attn_gate.weight", "self_attn.linear_gate.weight"},
    {"indexer.attn_k.weight", "self_attn.compressed_indexer.token_key_projection.weight"},
    {"indexer.k_norm.weight", "self_attn.compressed_indexer.token_key_norm.weight"},
    {"indexer_compressor_kv.weight", "self_attn.compressed_indexer.key_value_projection.weight"},
    {"indexer_compressor_value.weight", "self_attn.compressed_indexer.key_value_projection.weight"},
    {"indexer_compressor_gate.weight", "self_attn.compressed_indexer.key_gate_projection.weight"},
    {"indexer_compressor_ape.weight", "self_attn.compressed_indexer.intra_group_ape"},
    {"indexer_compressor_norm.weight", "self_attn.compressed_indexer.key_norm.weight"},
    {"indexer.attn_q_b.weight", "self_attn.compressed_indexer.query_projection.weight"},
    {"indexer.proj.weight", "self_attn.compressed_indexer.head_weight_projection.weight"},
    {"engram_kv.weight", "engram.kv.weight"}, {"engram_kv_b.weight", "engram.kv_b.weight"},
    {"engram_gate.weight", "engram.gate.weight"}, {"engram_lookup_norm.weight", "engram.lookup_norm.weight"},
    {"engram_pre_gamma.weight", "engram.pre_gamma.weight"}, {"engram_hc_scale.weight", "engram.hc_scale.weight"},
    {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"},
    {"ffn_down.weight", "mlp.down_proj.weight"},
    {"ffn_gate_inp.weight", "mlp.gate.weight"}, {"exp_probs_b.bias", "mlp.gate.e_score_correction_bias"},
    {"ffn_routed_down.weight", "mlp.routed_expert_down_proj.weight"},
    {"ffn_routed_up.weight", "mlp.routed_expert_up_proj.weight"},
    {"ffn_gate_shexp.weight", "mlp.shared_experts.gate_proj.weight"},
    {"ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight"},
    {"ffn_down_shexp.weight", "mlp.shared_experts.down_proj.weight"},
    {"ffn_gate_exps.weight", "mlp.experts.%d.gate_proj.weight"},
    {"ffn_up_exps.weight", "mlp.experts.%d.up_proj.weight"},
    {"ffn_down_exps.weight", "mlp.experts.%d.down_proj.weight"},
    {"nextn.eh_proj.weight", "eh_proj.weight"}, {"nextn.enorm.weight", "enorm.weight"},
    {"nextn.hnorm.weight", "hnorm.weight"}, {"nextn.shared_head_norm.weight", "shared_head.norm.weight"},
    {NULL, NULL}};

/* Mistral's NemoChonk (nemochonk): the int4g64 snapshot's names (tools/convert_nemochonk_int4.py) under the GGUF's
 * block index (nemochonk.c reads the blocks by it). The converter's values: the streams' read and write weights after
 * their sigmoids, the retention as the diagonal of hc_*_mix, ssm_a as -exp(A_log), the three convolutions as one
 * tensor (q, k then v channels); nemochonk.c takes them so. */
static const st_gg_name st_gg_nc_glob[] = {
    {"token_embd.weight", "tok_embeddings.weight"}, {"output.weight", "output.weight"},
    {"output_norm.weight", "norm.weight"}, {"hc_head_read.weight", "wide_residual_readout.read_logit"},
    {NULL, NULL}};
static const st_gg_name st_gg_nc_layer[] = {
    {"attn_norm.weight", "attention_norm.weight"}, {"ffn_norm.weight", "ffn_norm.weight"},
    {"hc_attn_read.weight", "attention_connection.reader.read_logit"},
    {"hc_attn_write.weight", "attention_connection.writer.write_logit"},
    {"hc_attn_mix.weight", "attention_connection.writer.discount.retention_logit"},
    {"hc_ffn_read.weight", "ffn_connection.reader.read_logit"},
    {"hc_ffn_write.weight", "ffn_connection.writer.write_logit"},
    {"hc_ffn_mix.weight", "ffn_connection.writer.discount.retention_logit"},
    {"hc_moe_read.weight", "shortcut_moe_reader.read_logit"},
    {"attn_q.weight", "attention.wq.weight"}, {"attn_k.weight", "attention.wk.weight"},
    {"attn_v.weight", "attention.wv.weight"}, {"attn_gate.weight", "attention.wo_gate.weight"},
    {"attn_output.weight", "attention.wo.weight"},
    {"ssm_alpha.weight", "attention.w_decay.weight"}, {"ssm_beta.weight", "attention.w_beta.weight"},
    {"ssm_conv1d.weight", "attention.conv1d.weight"}, {"ssm_a.weight", "attention.decay.A"},
    {"ssm_dt.bias", "attention.decay.dt_bias"}, {"ssm_norm.weight", "attention.o_norm.weight"},
    {"indexer.attn_q_b.weight", "attention.indexer.wq_b.weight"}, {"indexer.attn_k.weight", "attention.indexer.wk.weight"},
    {"indexer.proj.weight", "attention.indexer.weights_proj.weight"},
    {"indexer.q_norm.weight", "attention.indexer.q_input_norm.weight"},
    {"indexer.q_norm.bias", "attention.indexer.q_input_norm.bias"},
    {"indexer.k_norm.weight", "attention.indexer.k_norm.weight"}, {"indexer.k_norm.bias", "attention.indexer.k_norm.bias"},
    {"ffn_up.weight", "ffn.ffn.w1.weight"}, {"ffn_down.weight", "ffn.ffn.w2.weight"},
    {"ffn_pre_exp_norm.weight", "shortcut_moe_pre_norm.weight"},
    {"ffn_gate_inp.weight", "gate.weight"}, {"exp_probs_b.bias", "router_biases"},
    {"ffn_latent_down.weight", "routed_expert_down_proj.weight"}, {"ffn_latent_up.weight", "routed_expert_up_proj.weight"},
    {"ffn_routed_norm.weight", "routed_expert_norm.weight"},
    {"ffn_up_shexp.weight", "shared_experts.w1.weight"}, {"ffn_down_shexp.weight", "shared_experts.w2.weight"},
    {"ffn_up_exps.weight", "experts.%d.w1.weight"}, {"ffn_down_exps.weight", "experts.%d.w2.weight"},
    {NULL, NULL}};

/* NemoChonk's MTP head, its own mtp-*.gguf (blk.<layers>, gguf.json "mtp"): the snapshot's mtp_* names in full (the map's
 * layer prefix empty); its embedding and output are the model's */
static const st_gg_name st_gg_nc_mtp_glob[] = {   /* its copies of the model's embedding and output, apart (unread) */
    {"token_embd.weight", "mtp_file.tok_embeddings.weight"}, {"output.weight", "mtp_file.output.weight"}, {NULL, NULL}};
static const st_gg_name st_gg_nc_mtp_layer[] = {
    {"attn_norm.weight", "mtp_layers.0.attention_norm.weight"}, {"ffn_norm.weight", "mtp_layers.0.ffn_norm.weight"},
    {"attn_q.weight", "mtp_layers.0.attention.wq.weight"}, {"attn_k.weight", "mtp_layers.0.attention.wk.weight"},
    {"attn_v.weight", "mtp_layers.0.attention.wv.weight"}, {"attn_output.weight", "mtp_layers.0.attention.wo.weight"},
    {"indexer.attn_q_b.weight", "mtp_layers.0.attention.indexer.wq_b.weight"},
    {"indexer.attn_k.weight", "mtp_layers.0.attention.indexer.wk.weight"},
    {"indexer.proj.weight", "mtp_layers.0.attention.indexer.weights_proj.weight"},
    {"indexer.q_norm.weight", "mtp_layers.0.attention.indexer.q_input_norm.weight"},
    {"indexer.q_norm.bias", "mtp_layers.0.attention.indexer.q_input_norm.bias"},
    {"indexer.k_norm.weight", "mtp_layers.0.attention.indexer.k_norm.weight"},
    {"indexer.k_norm.bias", "mtp_layers.0.attention.indexer.k_norm.bias"},
    {"ffn_pre_exp_norm.weight", "mtp_layers.0.shortcut_moe_pre_norm.weight"},
    {"ffn_gate_inp.weight", "mtp_layers.0.gate.weight"}, {"exp_probs_b.bias", "mtp_layers.0.router_biases"},
    {"ffn_latent_down.weight", "mtp_layers.0.routed_expert_down_proj.weight"},
    {"ffn_latent_up.weight", "mtp_layers.0.routed_expert_up_proj.weight"},
    {"ffn_routed_norm.weight", "mtp_layers.0.routed_expert_norm.weight"},
    {"ffn_up_shexp.weight", "mtp_layers.0.shared_experts.w1.weight"}, {"ffn_down_shexp.weight", "mtp_layers.0.shared_experts.w2.weight"},
    {"ffn_up_exps.weight", "mtp_layers.0.experts.%d.w1.weight"}, {"ffn_down_exps.weight", "mtp_layers.0.experts.%d.w2.weight"},
    {"nextn.eh_proj.weight", "mtp_linear.weight"}, {"nextn.enorm.weight", "mtp_norm_e.weight"},
    {"nextn.hnorm.weight", "mtp_norm_h.weight"}, {"nextn.shared_head_norm.weight", "mtp_norm.weight"},
    {NULL, NULL}};

static const st_gg_map st_gguf_maps[] = {
    {"nemochonk", "layers.%d.", st_gg_nc_glob, st_gg_nc_layer, NULL, NULL},
    {"olmoe", "model.layers.%d.", st_gg_olmoe_glob, st_gg_olmoe_layer, NULL, NULL},
    {"mimo2", "model.layers.%d.", st_gg_mimo_glob, st_gg_mimo_layer, NULL, NULL},
    {"ergo", "layers.%d.", st_gg_ergo_glob, st_gg_ergo_layer, NULL, NULL},
    {"glm-dsa", "model.layers.%d.", st_gg_gdsa_glob, st_gg_gdsa_layer, NULL, NULL},
    {"mistral-large4", "model.layers.%d.", st_gg_ml4_glob, st_gg_ml4_layer, NULL, NULL},
    {"glm5-next", "model.language_model.layers.%d.", st_gg_g5n_glob, st_gg_g5n_layer, NULL, NULL},
    {"deepseek4", "layers.%d.", st_gg_dsv4_glob, st_gg_dsv4_layer, NULL, NULL},
    {"deepseek41", "layers.%d.", st_gg_dsv41_glob, st_gg_dsv41_layer, NULL, NULL},
    {"hy_v4_flash", "model.layers.%d.", st_gg_hy4_glob, st_gg_hy4_layer, NULL, NULL},
    {"dflash", "mtp.%d.", st_gg_dflash_glob, st_gg_dsv41_layer, NULL, NULL},
    {"kimi-k3", "model.layers.%d.", st_gg_k3_glob, st_gg_k3_layer, NULL, NULL},
    {"inkling", "model.layers.%d.", st_gg_ink_glob, st_gg_ink_layer, NULL, NULL},
    {"inkling2", "model.llm.layers.%d.", st_gg_ink2_glob, st_gg_ink2_layer, NULL, NULL},
    {"inkling2_loop", "model.llm.layers.%d.", st_gg_ink2_glob, st_gg_ink2_layer, NULL, NULL},
    {"inkling2_clip", "model.visual.backbone.layers.%d.", st_gg_ink2v_glob, st_gg_ink2v_layer, NULL, "v.blk.%d.%n"},
    {"qwen_image", "transformer_blocks.%d.", st_gg_qimg_glob, st_gg_qimg_layer,
     "model.diffusion_model.", "transformer_blocks.%d.%n"},
    {"qwen3vl", "model.language_model.layers.%d.", st_gg_q3vl_glob, st_gg_q3vl_layer, NULL, NULL},
};

static const st_gg_map *st_gguf_map(const char *arch) {
    for (size_t i = 0; arch && i < sizeof st_gguf_maps / sizeof *st_gguf_maps; i++)
        if (!strcmp(st_gguf_maps[i].arch, arch)) return &st_gguf_maps[i];
    return NULL;
}

/* The GGUF metadata of the model st_init_gguf opened (architecture, tokenizer, ...): the
 * engine reads its config from here or from the config.json the importer wrote. */
static gguf_ctx st_gguf_meta;
static gguf_ctx st_gguf_head;   /* gguf.json "dspark": a draft head's own GGUF, when there is one */
static gguf_ctx st_gguf_vis;    /* gguf.json "mmproj": Inkling-2's vision tower, when there is one */
static gguf_ctx st_gguf_mtp;    /* gguf.json "mtp": MiMo's MTP layers' own GGUF, when there is one */
static gguf_ctx st_gguf_eng;    /* gguf.json "engram": DeepSeek V4.1's or Hy4.1's engram table in a GGUF of its own */
static int st_gguf_active;

static int st_gguf_dtype(int type) {
    switch (type) {
        case GQ_F32: return 2;
        case GQ_F16: return 1;
        case GQ_BF16: return 0;
        default: break;
    }
    if (type == 26) return 7;   /* I32 (the hash router's table) */
    if (type == 24) return 3;   /* I8 */
    if (type == 27) return 6;   /* I64 */
    return ST_GGML_BASE + type;
}

static st_tensor *st_gguf_add(shards *S, const char *name) {
    if (S->n == S->cap) {
        S->cap *= 2;
        st_tensor *t = (st_tensor *)realloc(S->t, (size_t)S->cap * sizeof(st_tensor));
        if (!t) coli_load_fail(COLI_LOAD_FAIL_NOMEM, "out of memory indexing the GGUF");
        S->t = t;
    }
    st_tensor *t = &S->t[S->n++];
    memset(t, 0, sizeof *t);
    t->name = strdup(name);
    return t;
}

/* The colibri container's layout keys: per layer the three matrices' ggml types and bytes, the
 * slot's stride and each matrix's [cols, rows]; NULL when the GGUF is not one. */
typedef struct { const uint32_t *types; const uint64_t *bytes, *stride, *dims; int layers; } st_gg_packed;
static int st_gguf_packed(const gguf_ctx *G, st_gg_packed *p) {
    const char *layout = gguf_get_str(G, "colibri.layout");
    if (!layout) return 0;
    if (strcmp(layout, "expert-packed-v1")) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF: colibri layout '%s' is not one this build reads", layout);
    const gguf_kv *ty = gguf_get(G, "colibri.expert_types"), *by = gguf_get(G, "colibri.expert_bytes"),
                  *st = gguf_get(G, "colibri.expert_stride"), *di = gguf_get(G, "colibri.expert_dims");
    if (!di) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF: a colibri container without colibri.expert_dims (written before "
                                                   "this engine read containers): import the GGUF again");
    if (!ty || !by || !st || ty->type != GGUF_T_ARRAY || by->type != GGUF_T_ARRAY || st->type != GGUF_T_ARRAY ||
        di->type != GGUF_T_ARRAY || ty->atype != GGUF_T_U32 || by->atype != GGUF_T_U64 || st->atype != GGUF_T_U64 ||
        di->atype != GGUF_T_U64 || ty->n != 3 * st->n || by->n != 3 * st->n || di->n != 6 * st->n)
        coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF: the colibri container's expert layout keys disagree");
    *p = (st_gg_packed){ (const uint32_t *)ty->arr, (const uint64_t *)by->arr, (const uint64_t *)st->arr,
                         (const uint64_t *)di->arr, (int)st->n };
    return 1;
}

/* One GGUF's tensors into S under the checkpoint's names (map). `last`: the number '@' stands
 * for in a draft head's names (st_gg_dflash_glob). 1 when the file is a colibri container. */
static int st_gguf_index(shards *S, const gguf_ctx *G, const st_gg_map *map, const char *path,
                         const char *arch, int last, int *experts_out, int *renamed_out, int *kept_out) {
    int fds[ST_MAX_SHARDS];
    if (G->n_files > ST_MAX_SHARDS) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "%s: %d parts", path, G->n_files);
    for (int p = 0; p < G->n_files; p++) fds[p] = st_open_fd(S, G->paths[p]);
    int experts = 0, renamed = 0, kept = 0;
    char nm[512];
    st_gg_packed pk = {0};
    const int packed = st_gguf_packed(G, &pk);
    for (int i = 0; i < G->n_tensors; i++) {
        const gguf_tensor *t = &G->t[i];
        const char *hf = NULL; int L = -1, off = 0;
        int pl = -1, pn = 0;
        if (packed && sscanf(t->name, "blk.%d.ffn_exps_colibri%n", &pl, &pn) == 1 && !t->name[pn]) {
            /* a layer's packed experts: each kind's matrices at their place in every slot */
            static const char *kinds[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            if (pl < 0 || pl >= pk.layers || !gguf_packed_tensor_ok(t, pk.stride[pl]))
                coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: disagrees with the container's layout (an I8 tensor "
                                                      "[stride, experts])", t->name);
            uint64_t inner = 0;
            for (int k = 0; k < 3; k++) {
                const char *kh = NULL;
                for (const st_gg_name *e = map->layer; e->gg && !kh; e++) if (!strcmp(kinds[k], e->gg)) kh = e->hf;
                if (!kh || !strstr(kh, "%d"))
                    coli_load_fail(COLI_LOAD_FAIL_FORMAT, "%s: this engine reads %s's routed experts as whole tensors, not "
                                                          "a colibri container: import with --mode link", path, arch);
                const uint64_t b = pk.bytes[3 * pl + k], cols = pk.dims[6 * pl + 2 * k], rows = pk.dims[6 * pl + 2 * k + 1];
                const int ty = (int)pk.types[3 * pl + k];
                if (!gguf_file_type_ok(ty))
                    coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: matrix %d: type %d (%s) is not one a file holds",
                                   t->name, k, ty, gq_type_name(ty));
                if (!gguf_packed_matrix_ok(ty, cols, rows, b, pk.stride[pl] - inner))
                    coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: matrix %d disagrees with the container's layout", t->name, k);
                for (int64_t x = 0; x < t->ne[1]; x++) {
                    char rest[256], pre[64];
                    snprintf(rest, sizeof rest, kh, (int)x); snprintf(pre, sizeof pre, map->layer_fmt, pl);
                    snprintf(nm, sizeof nm, "%s%s", pre, rest);
                    st_tensor *s = st_gguf_add(S, nm);
                    s->fd = fds[t->file]; s->off = (int64_t)(t->off + (uint64_t)x * pk.stride[pl] + inner); s->nbytes = (int64_t)b;
                    s->dtype = st_gguf_dtype(ty);
                    s->rank = 2; s->shape[0] = (int64_t)rows; s->shape[1] = (int64_t)cols; s->numel = (int64_t)(rows * cols);
                }
                inner += b;
                experts++;
            }
            continue;
        }
        const size_t sl = map->strip ? strlen(map->strip) : 0;
        const char *base = sl && !strncmp(t->name, map->strip, sl) ? t->name + sl : t->name;
        for (const st_gg_name *e = map->globals; e->gg && !hf; e++) if (!strcmp(base, e->gg)) hf = e->hf;
        if (!hf && sscanf(base, map->gg_layer ? map->gg_layer : "blk.%d.%n", &L, &off) == 1 && L >= 0 && off)
            for (const st_gg_name *e = map->layer; e->gg && !hf; e++) if (!strcmp(base + off, e->gg)) hf = e->hf;
        if (hf && strchr(hf, '+')) {
            /* "a+b": the rows in equal parts, each its contiguous slice of the file (a row of any
             * ggml type is whole blocks) */
            char parts[256]; snprintf(parts, sizeof parts, "%s", hf);
            int k = 1; for (const char *c = parts; *c; c++) k += *c == '+';
            /* with "%d" (a+b per expert): [experts][rows][cols], each expert's slice cut the same way */
            const int pex = strstr(parts, "%d") != NULL;
            if ((pex ? t->n_dims != 3 || t->ne[2] < 1 || t->ne[2] > INT_MAX || t->nbytes % t->ne[2] : t->n_dims != 2) ||
                t->ne[1] % k || t->nbytes % k)
                coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: %lld rows do not split in %d", t->name, (long long)t->ne[1], k);
            const int NE = pex ? (int)t->ne[2] : 1;
            const int64_t eb = t->nbytes / NE, slice = eb / k, rows = t->ne[1] / k;
            if (eb % k) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: an expert's rows do not split in %d", t->name, k);
            for (int ex = 0; ex < NE; ex++) {
                char *p = parts;
                for (int x = 0; x < k; x++) {
                    char *plus = strchr(p, '+'); if (plus) *plus = 0;
                    char one[256]; if (pex) snprintf(one, sizeof one, p, ex); else snprintf(one, sizeof one, "%s", p);
                    if (L >= 0) { char pre[64]; snprintf(pre, sizeof pre, map->layer_fmt, L); snprintf(nm, sizeof nm, "%s%s", pre, one); }
                    else snprintf(nm, sizeof nm, "%s", one);
                    st_tensor *s = st_gguf_add(S, nm);
                    s->fd = fds[t->file]; s->off = (int64_t)t->off + eb * ex + slice * x; s->nbytes = slice;
                    s->dtype = st_gguf_dtype(t->type);
                    s->rank = 2; s->shape[0] = rows; s->shape[1] = t->ne[0]; s->numel = rows * t->ne[0];
                    if (plus) { *plus = '+'; p = plus + 1; }
                }
            }
            if (pex) experts++; else renamed++;
            continue;
        }
        char alias[256];   /* "a|b": the tensor under each name (st_gg_ink_layer's ffn_gscale) */
        const char *rest_names = NULL;
        if (hf && strchr(hf, '|')) {
            snprintf(alias, sizeof alias, "%s", hf);
            char *bar = strchr(alias, '|'); *bar = 0;
            hf = alias; rest_names = bar + 1;
        }
again:;
        const int per_expert = hf && strstr(hf, "%d") != NULL;
        const int dims = per_expert ? 2 : t->n_dims;
        if (per_expert && (t->n_dims != 3 || t->ne[2] > INT_MAX))
            coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: expert count does not fit the tensor index", t->name);
        const int E = per_expert ? (int)t->ne[2] : 1;
        if (per_expert && (t->n_dims != 3 || t->nbytes % E)) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: not [experts][rows][cols]", t->name);
        const int64_t slice = t->nbytes / E;
        for (int x = 0; x < E; x++) {
            if (!hf) snprintf(nm, sizeof nm, "%s", base);
            else {
                char rest[256];
                if (per_expert) snprintf(rest, sizeof rest, hf, x); else snprintf(rest, sizeof rest, "%s", hf);
                if (L >= 0) { char pre[64]; snprintf(pre, sizeof pre, map->layer_fmt, L); snprintf(nm, sizeof nm, "%s%s", pre, rest); }
                else snprintf(nm, sizeof nm, "%s", rest);
                char *at = strchr(nm, '@');   /* a draft head's last stage */
                if (at) { char tail[256]; snprintf(tail, sizeof tail, "%s", at + 1); snprintf(at, sizeof nm - (size_t)(at - nm), "%d%s", last, tail); }
            }
            st_tensor *s = st_gguf_add(S, nm);
            s->fd = fds[t->file]; s->off = (int64_t)t->off + slice * x; s->nbytes = slice;
            s->dtype = st_gguf_dtype(t->type);
            s->rank = dims; s->numel = 1;
            for (int d = 0; d < dims; d++) { s->shape[d] = t->ne[dims - 1 - d]; s->numel *= s->shape[d]; }
        }
        if (per_expert) experts++; else if (hf) renamed++; else kept++;
        if (rest_names) {
            char *bar = strchr((char *)rest_names, '|');
            if (bar) *bar = 0;
            hf = rest_names; rest_names = bar ? bar + 1 : NULL;
            goto again;
        }
    }
    *experts_out += experts; *renamed_out += renamed; *kept_out += kept;
    return packed;
}

/* 1 when snap_dir is a gguf_import folder and S now indexes its GGUF (and the draft head's,
 * gguf.json "dspark"), 0 when it is not one. A broken GGUF or one of an architecture without
 * a map is fatal (the folder says GGUF). */
static int st_init_gguf(shards *S, const char *snap_dir) {
    char gj[4096]; snprintf(gj, sizeof gj, "%s/gguf.json", snap_dir);
    FILE *f = fopen(gj, "rb");
    if (!f) return 0;
    char buf[16384]; size_t nb = fread(buf, 1, sizeof buf - 1, f); fclose(f); buf[nb] = 0;
    char *arena = NULL; jval *root = json_parse(buf, &arena);
    jval *gv = root ? json_get(root, "gguf") : NULL, *hv = root ? json_get(root, "dspark") : NULL;
    jval *av = root ? json_get(root, "arch") : NULL, *mv = root ? json_get(root, "mmproj") : NULL;
    jval *tv = root ? json_get(root, "mtp") : NULL, *ev = root ? json_get(root, "engram") : NULL;
    const char *g = gv && gv->t == J_STR ? gv->str : NULL;
    if (!g || !*g) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "%s: no \"gguf\" path", gj);
    char path[4096], hpath[4096] = "", jarch[64] = "", mpath[4096] = "", tpath[4096] = "", epath[4096] = "";
    if (ev && ev->t == J_STR && ev->str[0]) gguf_path_join(epath, sizeof epath, snap_dir, ev->str);
    if (tv && tv->t == J_STR && tv->str[0]) gguf_path_join(tpath, sizeof tpath, snap_dir, tv->str);
    if (av && av->t == J_STR) snprintf(jarch, sizeof jarch, "%s", av->str);
    gguf_path_join(path, sizeof path, snap_dir, g);
    if (hv && hv->t == J_STR && hv->str[0]) gguf_path_join(hpath, sizeof hpath, snap_dir, hv->str);
    if (mv && mv->t == J_STR && mv->str[0]) gguf_path_join(mpath, sizeof mpath, snap_dir, mv->str);
    free(arena);
    if (getenv("GGUF_CHECK")) gguf_header_only = 1;
    gguf_ctx *G = &st_gguf_meta;
    if (gguf_open(G, path)) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF: %s", G->err);
    const char *arch = gguf_get_str(G, "general.architecture");
    if (!arch && jarch[0]) arch = jarch;   /* a file without metadata: what the importer recognized */
    const st_gg_map *map = st_gguf_map(arch);
    if (!map) coli_load_fail(COLI_LOAD_FAIL_UNSUPPORTED, "%s: GGUF architecture '%s' has no tensor map in st_gguf.h", path, arch ? arch : "?");
    S->cap = G->n_tensors + 16; S->t = (st_tensor *)calloc((size_t)S->cap, sizeof(st_tensor));
    if (!S->t) coli_load_fail(COLI_LOAD_FAIL_NOMEM, "out of memory indexing the GGUF");
    int experts = 0, renamed = 0, kept = 0;
    const int packed = st_gguf_index(S, G, map, path, arch, 0, &experts, &renamed, &kept);
    int head = 0;
    if (hpath[0]) {   /* the draft head: its stages and its own tensors beside the model's */
        gguf_ctx *H = &st_gguf_head;
        if (gguf_open(H, hpath)) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: %s", hpath, H->err);
        const char *ha = gguf_get_str(H, "general.architecture");
        const int64_t stages = gguf_get_int(H, "dflash.block_count", 0);
        if (!ha || strcmp(ha, "dflash") || stages < 1 || stages > 16)
            coli_load_fail(COLI_LOAD_FAIL_FORMAT, "%s: not a DSpark head (architecture '%s', %lld stages)", hpath,
                           ha ? ha : "?", (long long)stages);
        const int was = S->n;
        st_gguf_index(S, H, st_gguf_map("dflash"), hpath, ha, (int)stages - 1, &experts, &renamed, &kept);
        head = S->n - was;
    }
    if (tpath[0] && arch && !strcmp(arch, "mimo2")) {   /* MiMo's MTP layers (the Qwen engines read their head themselves) */
        gguf_ctx *T = &st_gguf_mtp;
        if (gguf_open(T, tpath)) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: %s", tpath, T->err);
        const char *ta = gguf_get_str(T, "general.architecture");
        if (!ta || strcmp(ta, "mimo2")) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "%s: not MiMo's MTP layers (architecture '%s')", tpath, ta ? ta : "?");
        const st_gg_map mt = {"mimo2", map->layer_fmt, st_gg_none_glob, map->layer, NULL, NULL};
        st_gguf_index(S, T, &mt, tpath, ta, 0, &experts, &renamed, &kept);
    }
    if (tpath[0] && arch && !strcmp(arch, "nemochonk")) {   /* NemoChonk's MTP head */
        gguf_ctx *T = &st_gguf_mtp;
        if (gguf_open(T, tpath)) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: %s", tpath, T->err);
        const char *ta = gguf_get_str(T, "general.architecture");
        if (!ta || strcmp(ta, "nemochonk")) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "%s: not NemoChonk's MTP head (architecture '%s')", tpath, ta ? ta : "?");
        const st_gg_map mt = {"nemochonk", "", st_gg_nc_mtp_glob, st_gg_nc_mtp_layer, NULL, NULL};
        st_gguf_index(S, T, &mt, tpath, ta, 0, &experts, &renamed, &kept);
    }
    int eng = 0;
    if (epath[0] && arch && (!strcmp(arch, "deepseek41") || !strcmp(arch, "hy_v4_flash"))) {   /* the engram's table: per_layer_token_embd under the model's map */
        gguf_ctx *E = &st_gguf_eng;
        if (gguf_open(E, epath)) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: %s", epath, E->err);
        const int was = S->n;
        if (S->n + E->n_tensors + 16 > S->cap) {
            S->cap = S->n + E->n_tensors + 16;
            st_tensor *t = (st_tensor *)realloc(S->t, (size_t)S->cap * sizeof(st_tensor));
            if (!t) coli_load_fail(COLI_LOAD_FAIL_NOMEM, "out of memory indexing the GGUF");
            S->t = t;
        }
        st_gguf_index(S, E, map, epath, arch, 0, &experts, &renamed, &kept);
        eng = S->n - was;
        if (!eng) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "%s: no engram table in it", epath);
    }
    int vis = 0;
    if (mpath[0] && arch && (!strcmp(arch, "inkling2") || !strcmp(arch, "inkling2_loop"))) {   /* the vision tower's own file (the other engines read theirs) */
        gguf_ctx *V = &st_gguf_vis;
        if (gguf_open(V, mpath)) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: %s", mpath, V->err);
        /* Inkling-2-Mini's names it clip.vision.projector_type inkling2v (llama.cpp's later names) */
        const char *va = gguf_get_str(V, "general.architecture"), *vp = gguf_get_str(V, "clip.projector_type");
        if (!vp) vp = gguf_get_str(V, "clip.vision.projector_type");
        if (!va || strcmp(va, "clip") || !vp || (strcmp(vp, "inkling2") && strcmp(vp, "inkling2v")))
            coli_load_fail(COLI_LOAD_FAIL_FORMAT, "%s: not Inkling-2's vision tower (architecture '%s', projector '%s')", mpath,
                           va ? va : "?", vp ? vp : "?");
        const int was = S->n;
        if (S->n + V->n_tensors + 16 > S->cap) {
            S->cap = S->n + V->n_tensors + 16;
            st_tensor *t = (st_tensor *)realloc(S->t, (size_t)S->cap * sizeof(st_tensor));
            if (!t) coli_load_fail(COLI_LOAD_FAIL_NOMEM, "out of memory indexing the GGUF");
            S->t = t;
        }
        st_gguf_index(S, V, st_gguf_map("inkling2_clip"), mpath, va, 0, &experts, &renamed, &kept);
        vis = S->n - was;
    }
    S->hcap = 1; while (S->hcap < S->n * 2) S->hcap <<= 1;
    S->hidx = (int *)malloc((size_t)S->hcap * sizeof(int));
    if (!S->hidx) coli_load_fail(COLI_LOAD_FAIL_NOMEM, "out of memory indexing the GGUF");
    for (int i = 0; i < S->hcap; i++) S->hidx[i] = -1;
    for (int i = 0; i < S->n; i++) {
        if (st_find(S, S->t[i].name)) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF: two tensors map to %s", S->t[i].name);
        uint64_t h = st_hash(S->t[i].name) & (uint64_t)(S->hcap - 1);
        while (S->hidx[h] >= 0) h = (h + 1) & (uint64_t)(S->hcap - 1);
        S->hidx[h] = i;
    }
    st_gguf_active = 1;
    fprintf(stderr, "[gguf] %s: %s, %d part(s), %d tensors under the checkpoint's names (%d renamed, %d %s per expert, "
                    "%d kept as named), read in place\n",
            path, arch, G->n_files, S->n, renamed, experts,
            packed ? "matrices of the container's expert slots" : "fused expert tensors split", kept);
    if (head) fprintf(stderr, "[gguf] the DSpark head from %s: %d of those tensors\n", hpath, head);
    if (vis) fprintf(stderr, "[gguf] the vision tower from %s: %d of those tensors\n", mpath, vis);
    if (eng) fprintf(stderr, "[gguf] the engram table from %s\n", epath);
    return 1;
}

#endif /* ST_GGUF_H */
