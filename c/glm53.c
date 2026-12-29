/* GLM-5.3-Flash inference engine in pure C — sibling of kimi_k3.c / colibri.c /
 * deepseek_v4.c / inkling.c / qwen36.c / olmoe.c, sharing st.h / json.h / tok.h /
 * quant.h / compat.h.
 *
 * The name says GLM, but the skeleton is Kimi K3's, not GLM-5.2's: a hybrid
 * stack of linear-attention layers punctuated by full attention, over a
 * streamed MoE. That is why this file starts from kimi_k3.c and borrows the
 * indexer from colibri.c and the hyper-connections from deepseek_v4.c, instead
 * of extending the GLM engine.
 *
 * Architecture, read off the released checkpoint (321.34 B parameters measured
 * from the shard headers; the card says 320 B total / 18 B active):
 *
 *   - 45 text layers plus one MTP layer (index 45), hidden 4096, vocab 154880.
 *   - Hybrid attention, pattern (KDA KDA KDA FULL) repeating: 34 KDA linear
 *     layers and 11 DeepSeek-sparse-attention layers at 3, 7, ... 43, plus the
 *     MTP layer's own full-attention block. config.layer_types is explicit and
 *     is what this engine follows; linear_attn_config.kda_layers agrees.
 *   - MLA with kv_lora 512, q_lora 1536, qk_nope 256 and **qk_rope 0**: the
 *     full-attention layers are NoPE, exactly like K3. Position lives in the
 *     KDA decay and short convolutions, not in a rotation.
 *   - DSA lightning indexer on every full-attention layer, with k-pooling:
 *     keys are grouped into pools of index_kpool=4, the pools are scored
 *     instead of the tokens, the top index_topk/kpool pools are expanded back
 *     into token indices and the incomplete tail pool is always appended
 *     (index_kpool_always_select_tail). Two tensors carry it that GLM-5.2's
 *     indexer does not have: index_kpool_compress_ape and _compress_gate.
 *   - Manifold-Constrained Hyper-Connections (mHC, hc_mult 4, 20 Sinkhorn
 *     iterations) replace the plain residual at both sites of every layer —
 *     the same mHC DeepSeek V4 uses, down to the config keys, so the split
 *     into pre/post/comb and the Sinkhorn projection are shared code.
 *   - MoE: 288 routed experts (top-8) plus 1 shared expert per layer from
 *     layer 3 on, moe_intermediate 2048, sigmoid scoring with noaux_tc and
 *     e_score_correction_bias, routed_scaling_factor 2.5. The first three
 *     layers are dense (intermediate 12288).
 *   - Natively multimodal: a 24-block ViT (hidden 1024, patch 14, 448 px,
 *     spatial merge 2) whose patches are projected to 4096 and substituted at
 *     the image-token positions of the text stream. Text-only prompts never
 *     touch it.
 *
 * KDA recurrence — the same Kimi Delta Attention kimi_k3.c already reproduces
 * token-exact against the vendor, verified line by line against
 * transformers' recurrent_kimi_delta_attention:
 *     q,k,v = SiLU(ShortConv4(W{q,k,v} x));  q,k L2-normalized, q *= d^-0.5
 *     z  = W_fb(W_fa x) + dt_bias
 *     gk = gmin * sigmoid(exp(A_log[h]) * z),  gmin = gate_lower_bound = -5
 *     S  = (I - beta k k^T) Diag(exp(gk)) S + beta k v^T,  beta = sigmoid(W_b x)
 *     o  = S^T q;  out = W_o [ sigmoid(W_gb(W_ga x)) * RMSNorm_head(o) ]
 * One difference from K3: the output gate is LOW-RANK here (g_a_proj into
 * head_dim, then g_b_proj back out), where K3 has a single full g_proj.
 *
 * Container: tools/convert_glm53.py writes routed experts as int4 group-scaled
 * gs64 (`name` U8 + `name.qs` F32, fmt=4 — the same container GLM-5.2 uses,
 * measured cosine 0.994 against the fp8 source on real weights) and everything
 * else as BF16, quantized at LOAD TIME here. That split is deliberate: the
 * non-expert weights are 3% of the bytes, so keeping them exact on disk costs
 * ~14 GB and means retuning dense precision never requires re-downloading the
 * checkpoint.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <pthread.h>   /* ehit_mark publishes the lazy HITS table under a lock */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdarg.h>

#include "cpu_check.h"   /* the processor runs what this build assumes, or it says so (#1979) */
#include "cli_args.h"
#include "json.h"
#include "stop_ids.h"
#define ST_GGUF   /* a gguf_import folder reads as the checkpoint (st_gguf.h) */
#include "st.h"
#include "ggml_view.h"
#include "quant.h"
#include "fp8_format.h"
#include "tok.h"
#include "omp_tune.h"
#ifdef COLI_METAL
#include "backend_metal.h"
static int g_metal_ready = 0;
/* Runtime proof for the routed-expert path. These counters intentionally count
 * cache-sized MoE blocks, not individual matmuls: one successful block means
 * gate/up/clamped-SwiGLU/down/scatter all completed on Metal. */
static uint64_t g_metal_moe_attempt = 0;
static uint64_t g_metal_moe_ok = 0;
static uint64_t g_metal_moe_fallback = 0;
static uint64_t g_metal_moe_rows = 0;
#endif
#ifdef COLI_VULKAN
#include "backend_vulkan.h"
#include "vk_tier.h"        /* the routed-expert tier the MoE engines share */
static int g_vk_ready = 0;  /* COLI_VULKAN=1 and the device opened */
static int g_vk_dense = 0;  /* the resident matrices run there (coli_vk_dense_decide) */
/* A partial chain (glm53_chain.h, vkc_fit): the device holds the first N layers only, or
 * not the head. mv and mm then multiply on the device only what is there already: a
 * matrix without a device copy stays on the CPU (G53_VK_MAY). A matrix of the second
 * device's layers (COLI_VK_CHAIN_LAYERS2) is only its chain's to read. */
static int g_g53_partial = 0;
#define G53_VK_MAY(w) ((!g_g53_partial || (w)->vk != NULL) && !((w)->vk && coli_vk_tensor_dev((const ColiVkTensor *)(w)->vk)))
#endif
#include "xtier.h"          /* the routed-expert tier on Vulkan or CUDA (XT); stubs without either */
#ifdef COLI_CUDA
#include "backend_cuda.h"
#include "cu_dense.h"       /* the dense matrices on the tier's CUDA device, a matrix at a time */
static int g_g53_cu = 0;    /* COLI_CUDA=1 and the device opened for the tier */
static size_t g_g53_cud;    /* the room the dense matrices take there (cud_open) */
#endif
#include "compat.h"
#include "coli_env.h"
#include "coli_team_pin.h"  /* COLI_TEAM_PIN: a decode's team pinned one a core, a prompt's free */
#include "serve_poll.h"          /* CANCEL a meta' turno (#1332) */
#include "route_trace.h"
#include "expert_ledger.h"   /* G53_LOOKAHEAD: which experts to read ahead, by measured precision */
#include "decode_batch.h"   /* coli_submit_ext, coli_logprob_tail: canale logprobs */
#include "serve_codec.h"    /* the request frames, as the sibling engines read them */
#include "pin_pool.h"       /* piu scatti annidati dello stato */
#include <time.h>
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include "hyper_connections.h"   /* mHC, condiviso con deepseek_v4.c */

/* ---------- config ----------
 * Nested like Kimi K3's: the root carries the vision wrapper and `text_config`
 * carries the language model. A text-only export therefore has the text keys at
 * the root, and both shapes are accepted. */
typedef struct {
    /* text */
    int hidden, n_layers, vocab, first_dense, dense_inter;
    int n_heads, q_lora, kv_lora, qk_nope, qk_rope, v_head, qk_head;
    int n_experts, topk, moe_inter, n_shared;
    float routed_scale, eps, swiglu_limit;
    int n_mtp;                       /* num_nextn_predict_layers (1) */
    /* KDA */
    int kda_heads, kda_hd, kda_proj, conv_k;
    float gate_lb;
    /* DSA indexer with k-pooling */
    int index_topk, index_nh, index_hd, index_kpool, index_kpool_tail;
    /* mHC */
    int hc_mult, hc_iters;
    float hc_eps;
    /* per-layer kind: 1 = full attention (MLA + indexer), 0 = KDA */
    unsigned char is_full[128];
    /* vision (0 = text-only checkpoint) */
    int vis_layers, vis_hidden, vis_heads, vis_inter, vis_patch, vis_temporal;
    int vis_merge, vis_out_hidden, vis_proj_inter, vis_image_size, vis_in_ch;
    float vis_swiglu_limit, vis_eps;
    int image_token, image_start_token, image_end_token;
    int video_token, video_start_token, video_end_token;
} Cfg;

static char g_glm53_usage[2100];

/* Routing telemetry belongs to the standalone/serve lifecycle. Segment may
 * host multiple engines in one process, while route_trace.h owns one process-
 * global stream/counter set, so range-native Segment loads stay detached. */
static void glm53_telemetry_init(const char *snap, const Cfg *c) {
    rt_init("glm53", c->n_layers, c->n_experts);
    for (int i = 0; i < c->first_dense; i++) rt_drop_row(i);
    rt_drop_row(c->n_layers);                    /* inclusive extra row; no routed MTP here */

    const char *up = getenv("COLI_USAGE");
    if (up && *up) snprintf(g_glm53_usage, sizeof g_glm53_usage, "%s", up);
    else snprintf(g_glm53_usage, sizeof g_glm53_usage, "%s/.coli_usage", snap);

    int64_t history = rt_load(g_glm53_usage);
    if (history > 0)
        fprintf(stderr, "[USAGE] expert history: %lld selections (%s)\n",
                (long long)history, g_glm53_usage);
}

static void glm53_telemetry_save(void) {
    if (g_glm53_usage[0]) rt_save(g_glm53_usage, 0);
}

static double req_num(jval *object, const char *key) {
    jval *value = json_get(object, key);
    if (!value || value->t != J_NUM) {
        fprintf(stderr, "config.json: missing or non-numeric \"%s\"\n", key);
        exit(1);
    }
    return value->num;
}

static double opt_num(jval *object, const char *key, double fallback) {
    jval *value = object ? json_get(object, key) : NULL;
    return (value && value->t == J_NUM) ? value->num : fallback;
}

static int opt_bool(jval *object, const char *key, int fallback) {
    jval *value = object ? json_get(object, key) : NULL;
    if (!value) return fallback;
    if (value->t == J_BOOL) return value->boolean;
    if (value->t == J_NUM) return value->num != 0.0;
    return fallback;
}

/* layer_types is the authority on which layers are full attention. The
 * linear_attn_config.{kda_layers,full_attn_layers} lists say the same thing;
 * disagreeing checkpoints are refused rather than guessed at, because picking
 * the wrong kind for one layer produces plausible-looking garbage. */
static void load_layer_kinds(Cfg *c, jval *text) {
    memset(c->is_full, 0, sizeof(c->is_full));
    jval *types = json_get(text, "layer_types");
    if (!types || types->t != J_ARR || types->len != c->n_layers) {
        fprintf(stderr, "config.json: layer_types must list %d entries\n", c->n_layers);
        exit(1);
    }
    int full = 0;
    for (int i = 0; i < types->len; i++) {
        jval *entry = types->kids[i];
        if (!entry || entry->t != J_STR) {
            fprintf(stderr, "config.json: layer_types[%d] is not a string\n", i);
            exit(1);
        }
        if (strstr(entry->str, "linear")) {
            c->is_full[i] = 0;
        } else if (strstr(entry->str, "attention") || strstr(entry->str, "full")) {
            c->is_full[i] = 1;
            full++;
        } else {
            fprintf(stderr, "config.json: unknown layer type \"%s\" at %d\n", entry->str, i);
            exit(1);
        }
    }
    jval *linear = json_get(text, "linear_attn_config");
    jval *full_list = linear ? json_get(linear, "full_attn_layers") : NULL;
    if (full_list && full_list->t == J_ARR) {
        if (full_list->len != full) {
            fprintf(stderr, "config.json: full_attn_layers lists %d layers, "
                            "layer_types marks %d\n", full_list->len, full);
            exit(1);
        }
        for (int i = 0; i < full_list->len; i++) {
            int index = (int)full_list->kids[i]->num;
            if (index < 0 || index >= c->n_layers || !c->is_full[index]) {
                fprintf(stderr, "config.json: full_attn_layers disagrees with "
                                "layer_types at %d\n", index);
                exit(1);
            }
        }
    }
    /* The MTP block is a full-attention layer that lives past num_hidden_layers
     * and is not described by layer_types. */
    if (c->n_layers < (int)sizeof(c->is_full)) c->is_full[c->n_layers] = 1;
}

static void load_vision(Cfg *c, jval *root) {
    jval *vision = json_get(root, "vision_config");
    if (!vision || vision->t != J_OBJ) { c->vis_layers = 0; return; }
    c->vis_layers      = (int)req_num(vision, "depth");
    c->vis_hidden      = (int)req_num(vision, "hidden_size");
    c->vis_heads       = (int)req_num(vision, "num_heads");
    c->vis_inter       = (int)req_num(vision, "intermediate_size");
    c->vis_patch       = (int)req_num(vision, "patch_size");
    c->vis_temporal    = (int)opt_num(vision, "temporal_patch_size", 2);
    c->vis_merge       = (int)opt_num(vision, "spatial_merge_size", 2);
    c->vis_out_hidden  = (int)opt_num(vision, "out_hidden_size", c->hidden);
    c->vis_proj_inter  = (int)opt_num(vision, "projection_intermediate_size", 0);
    c->vis_image_size  = (int)opt_num(vision, "image_size", 448);
    c->vis_in_ch       = (int)opt_num(vision, "in_channels", 3);
    c->vis_swiglu_limit= (float)opt_num(vision, "swiglu_limit", 10.0);
    c->vis_eps         = (float)opt_num(vision, "rms_norm_eps", 1e-5);
    c->image_token       = (int)opt_num(root, "image_token_id", -1);
    c->image_start_token = (int)opt_num(root, "image_start_token_id", -1);
    c->image_end_token   = (int)opt_num(root, "image_end_token_id", -1);
    c->video_token       = (int)opt_num(root, "video_token_id", -1);
    c->video_start_token = (int)opt_num(root, "video_start_token_id", -1);
    c->video_end_token   = (int)opt_num(root, "video_end_token_id", -1);
    if (c->vis_layers < 1 || c->vis_layers > 128 || c->vis_hidden < 1 ||
        c->vis_heads < 1 || c->vis_hidden % c->vis_heads ||
        c->vis_patch < 1 || c->vis_merge < 1 || c->vis_out_hidden != c->hidden) {
        fprintf(stderr, "config.json: vision_config out of range "
                        "(out_hidden_size must equal the text hidden size)\n");
        exit(1);
    }
}

static void load_cfg(Cfg *c, const char *snap) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", snap);
    char *buffer = NULL;
    {
        FILE *stream = fopen(path, "rb");
        if (!stream) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
        if (fseek(stream, 0, SEEK_END)) { fprintf(stderr, "%s: not seekable\n", path); exit(1); }
        long length = ftell(stream);
        if (length < 2 || fseek(stream, 0, SEEK_SET)) {
            fprintf(stderr, "%s: unusable\n", path); exit(1); }
        buffer = malloc((size_t)length + 1);
        if (!buffer) { fprintf(stderr, "OOM reading config\n"); exit(1); }
        if (fread(buffer, 1, (size_t)length, stream) != (size_t)length) {
            fprintf(stderr, "%s: short read\n", path); exit(1); }
        buffer[length] = 0;
        fclose(stream);
    }
    char *arena = NULL;
    jval *root = json_parse(buffer, &arena);
    if (!root || root->t != J_OBJ) { fprintf(stderr, "%s: not a JSON object\n", path); exit(1); }
    memset(c, 0, sizeof(*c));

    jval *tc = json_get(root, "text_config");
    if (!tc || tc->t != J_OBJ) tc = root;      /* text-only export */

    c->hidden      = (int)req_num(tc, "hidden_size");
    c->n_layers    = (int)req_num(tc, "num_hidden_layers");
    c->vocab       = (int)req_num(tc, "vocab_size");
    /* Il checkpoint reale dichiara first_k_dense_replace; la fixture tiny usa
     * mlp_layer_types. Accettiamo entrambi invece di imporne uno: sono la
     * stessa informazione detta in due modi, e rifiutare la fixture
     * significherebbe non poter provare il motore senza 194 GB. */
    {
        jval *fkd = json_get(tc, "first_k_dense_replace");
        if (fkd && fkd->t == J_NUM) {
            c->first_dense = (int)fkd->num;
        } else {
            jval *kinds = json_get(tc, "mlp_layer_types");
            if (!kinds || kinds->t != J_ARR) {
                fprintf(stderr, "config.json: requires first_k_dense_replace "
                                "or mlp_layer_types\n");
                exit(1);
            }
            c->first_dense = kinds->len;
            for (int i = 0; i < kinds->len; i++)
                if (kinds->kids[i]->t == J_STR && strstr(kinds->kids[i]->str, "sparse")) {
                    c->first_dense = i;
                    break;
                }
        }
    }
    c->dense_inter = (int)req_num(tc, "intermediate_size");
    c->n_heads     = (int)req_num(tc, "num_attention_heads");
    c->q_lora      = (int)req_num(tc, "q_lora_rank");
    c->kv_lora     = (int)req_num(tc, "kv_lora_rank");
    c->qk_nope     = (int)req_num(tc, "qk_nope_head_dim");
    c->qk_rope     = (int)opt_num(tc, "qk_rope_head_dim", 0);
    c->v_head      = (int)req_num(tc, "v_head_dim");
    c->n_experts   = (int)req_num(tc, "n_routed_experts");
    c->topk        = (int)req_num(tc, "num_experts_per_tok");
    c->moe_inter   = (int)req_num(tc, "moe_intermediate_size");
    c->n_shared    = (int)opt_num(tc, "n_shared_experts", 1);
    c->routed_scale= (float)opt_num(tc, "routed_scaling_factor", 1.0);
    c->eps         = (float)opt_num(tc, "rms_norm_eps", 1e-6);
    c->swiglu_limit= (float)opt_num(tc, "swiglu_limit", 0.0);
    c->n_mtp       = (int)opt_num(tc, "num_nextn_predict_layers", 0);
    c->qk_head     = c->qk_nope + c->qk_rope;

    jval *linear = json_get(tc, "linear_attn_config");
    if (!linear || linear->t != J_OBJ) {
        fprintf(stderr, "config.json: missing linear_attn_config\n"); exit(1);
    }
    c->kda_heads = (int)req_num(linear, "num_heads");
    c->kda_hd    = (int)req_num(linear, "head_dim");
    c->conv_k    = (int)req_num(linear, "short_conv_kernel_size");
    c->gate_lb   = (float)opt_num(linear, "gate_lower_bound", -5.0);
    c->kda_proj  = c->kda_heads * c->kda_hd;

    c->index_topk       = (int)opt_num(tc, "index_topk", 0);
    c->index_nh         = (int)opt_num(tc, "index_n_heads", 0);
    c->index_hd         = (int)opt_num(tc, "index_head_dim", 0);
    c->index_kpool      = (int)opt_num(tc, "index_kpool", 1);
    c->index_kpool_tail = opt_bool(tc, "index_kpool_always_select_tail", 0);

    c->hc_mult  = (int)opt_num(tc, "hc_mult", 1);
    c->hc_iters = (int)opt_num(tc, "hc_sinkhorn_iters", 0);
    c->hc_eps   = (float)opt_num(tc, "hc_eps", 1e-6);

    load_layer_kinds(c, tc);
    load_vision(c, root);

    if (c->hidden < 1 || c->hidden > 65536 ||
        c->n_layers < 1 || c->n_layers > 120 ||
        c->vocab < 1 || c->vocab > (1 << 22) ||
        c->n_experts < 1 || c->n_experts > 4096 ||
        c->topk < 1 || c->topk > 64 || c->topk > c->n_experts ||
        c->kda_proj < 1 || c->kda_proj > (1 << 20) ||
        c->conv_k < 1 || c->conv_k > 8 ||
        c->moe_inter % 32 || c->kda_hd > 512 || c->kv_lora > 4096 ||
        c->first_dense < 0 || c->first_dense > c->n_layers ||
        c->index_kpool < 1 || c->index_kpool > 64 ||
        c->hc_mult < 1 || c->hc_mult > 8) {
        fprintf(stderr, "config.json: dimension out of range\n"); exit(1);
    }
    /* L'esperto condiviso e' largo moe_inter * n_shared, e il FFN gli da' i
     * buffer del piu' largo fra denso e routed (ffn_layer_ex, glm53_chain.h). */
    if (c->n_shared < 1 || (int64_t)c->moe_inter * c->n_shared >
                           (c->dense_inter > c->moe_inter ? c->dense_inter : c->moe_inter)) {
        fprintf(stderr, "config.json: n_shared_experts=%d does not fit the FFN buffers\n",
                c->n_shared);
        exit(1);
    }
    /* qk_rope must be zero: a rotary GLM-5.3 would need position handling this
     * engine deliberately does not have, and silently ignoring the rotation
     * would produce a model that answers fluently and wrongly. */
    if (c->qk_rope != 0) {
        fprintf(stderr, "config.json: qk_rope_head_dim=%d, but this engine "
                        "implements the NoPE full-attention of GLM-5.3\n", c->qk_rope);
        exit(1);
    }
    free(arena);
    free(buffer);
}

static void cfg_report(const Cfg *c) {
    int full = 0, kda = 0;
    for (int i = 0; i < c->n_layers; i++) { if (c->is_full[i]) full++; else kda++; }
    double expert_params = (double)c->n_experts * 3.0 * c->hidden * c->moe_inter *
                           (c->n_layers - c->first_dense + (c->n_mtp ? 1 : 0));
    fprintf(stderr,
        "GLM-5.3-Flash: %d layers (%d KDA + %d full) + %d MTP, hidden %d, vocab %d\n"
        "  MoE      : %d routed (top-%d) + %d shared, inter %d, from layer %d, scale %.2f\n"
        "  KDA      : %d heads x %d, conv %d, gate floor %.1f\n"
        "  MLA      : q_lora %d, kv_lora %d, qk %d (nope, NoPE), v %d, %d heads\n"
        "  indexer  : top-%d, %d heads x %d, kpool %d%s\n"
        "  mHC      : mult %d, %d Sinkhorn iterations\n"
        "  vision   : %s\n"
        "  routed experts: %.1f B parameters (%.0f GB at int4-g64)\n",
        c->n_layers, kda, full, c->n_mtp, c->hidden, c->vocab,
        c->n_experts, c->topk, c->n_shared, c->moe_inter, c->first_dense, c->routed_scale,
        c->kda_heads, c->kda_hd, c->conv_k, (double)c->gate_lb,
        c->q_lora, c->kv_lora, c->qk_nope, c->v_head, c->n_heads,
        c->index_topk, c->index_nh, c->index_hd, c->index_kpool,
        c->index_kpool_tail ? " (+tail)" : "",
        c->hc_mult, c->hc_iters,
        c->vis_layers ? "yes" : "text-only checkpoint",
        expert_params / 1e9, expert_params * 0.5625 / 1e9);
    if (c->vis_layers)
        fprintf(stderr,
        "             %d blocks x %d, %d heads, patch %d, %dpx, merge %d -> %d\n",
        c->vis_layers, c->vis_hidden, c->vis_heads, c->vis_patch,
        c->vis_image_size, c->vis_merge, c->vis_out_hidden);
}

#ifdef GLM53_CFG_MAIN_UNUSED
/* Config-only entry point: `glm53_cfg <model_dir>` parses and reports, so the
 * parser can be checked against a real checkpoint before any weight exists. */
int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <model_dir>\n", argv[0]); return 2; }
    Cfg c;
    load_cfg(&c, argv[1]);
    cfg_report(&c);
    return 0;
}
#endif

/* ---------- RAM-resident weight ----------
 * Same shape as kimi_k3.c's: either f32, int8 per-row, or int4 group-scaled.
 * The container written by tools/convert_glm53.py is U8 + `.qs` F32, which is
 * exactly what K3's loader already reads, so the two engines share a format
 * rather than each inventing one. */
typedef struct {
    int fmt;                              /* 0 = f32, 8 = int8 per-row, 4 = int4-g64 */
    float *f;
    int8_t *q8;
    uint8_t *q4;
    float *s;                             /* scales: [O] per-row, or [O*ngroups] */
    int O, I, gs;
} W;

/* ---------- layer structures ----------
 * Mirrors kimi_k3.c's shapes, with the GLM-5.3 differences called out where
 * they bite: the KDA output gate is low-rank here, the full-attention layers
 * are NOT gated (K3's are), and every layer carries two mHC sites instead of a
 * plain residual. */
typedef struct {                          /* KDA (linear attention) layer */
    W q, k, v, o;                         /* [proj x hidden] x3, [hidden x proj] */
    W ga, gb;                             /* low-rank output gate: hidden->hd->proj */
    float *conv_q, *conv_k, *conv_v;      /* [proj*conv_k] depthwise taps */
    float *fa, *fb;                       /* decay low-rank: [hd,hidden], [proj,hd] */
    float *bp;                            /* beta projection [heads,hidden] */
    float *dt, *A, *onw;                  /* dt_bias[proj], exp(A_log)[heads], o_norm[hd] */
} Kda;

typedef struct {                          /* MLA + DSA indexer (full attention) */
    W qa, qb, kva, kvb, o;
    float *qa_ln, *kva_ln;
    W wq, wk, wp;                         /* indexer: wq_b, wk, weights_proj */
    float *knw, *knb;                     /* indexer key LayerNorm (weight + bias) */
    float *kpool_ape;                     /* [kpool, index_hd] pool position bias */
    W kpool_gate;                         /* [index_hd, hidden] compression gate */
} Mla;

typedef struct {                          /* MoE (routed streamed + shared resident) */
    float *router, *rbias;                /* [E,hidden] f32, [E] correction bias */
    W sh_gate, sh_up, sh_down;
} Moe;

typedef struct {
    int full;                             /* 1 = MLA + indexer, 0 = KDA */
    int dense;                            /* 1 = plain MLP (layers < first_dense) */
    Kda a;
    Mla m;
    Moe moe;
    W d_gate, d_up, d_down;               /* dense layers only */
    float *in_ln, *post_ln;
    /* mHC, two sites per layer. fn is [(2+H)*H, H*hidden], base [(2+H)*H],
     * scale [3]; the split into pre/post/comb and the Sinkhorn projection are
     * the same as DeepSeek V4's. Absent on the MTP layer. */
    float *hc_attn_fn, *hc_attn_base, *hc_attn_scale;
    float *hc_ffn_fn,  *hc_ffn_base,  *hc_ffn_scale;
    /* MTP layer only */
    W mtp_eh;
    float *mtp_enorm, *mtp_hnorm, *mtp_head_norm;
} Layer;

/* ---------- tensor names ----------
 * One place builds every name the engine asks for. The checkpoint prefixes the
 * language model with `model.language_model.` because the root is the vision
 * wrapper; a text-only export drops it. Both are probed, and the choice is made
 * once from a tensor that must exist either way. */
typedef struct {
    const char *prefix;                   /* "model.language_model." or "model." */
    const char *visual;                   /* "model.visual." */
} Names;

#define GLM53_NAME(dst, fmt, ...) snprintf((dst), sizeof(dst), (fmt), __VA_ARGS__)

/* Emits, in load order, every tensor this engine will look for. `sink` is
 * called with (name, required); a NULL model just prints them, which is how
 * the mapping gets checked against a real checkpoint index before any weight
 * has been downloaded. */
static void glm53_walk_tensors(const Cfg *c, const Names *n,
                               void (*sink)(void *, const char *, int),
                               void *user) {
    char name[512];
#define EMIT(required, fmt, ...) do { \
        GLM53_NAME(name, fmt, __VA_ARGS__); sink(user, name, (required)); } while (0)
    EMIT(1, "%sembed_tokens.weight", n->prefix);
    EMIT(1, "%snorm.weight", n->prefix);
    sink(user, "lm_head.weight", 1);

    int last = c->n_layers + (c->n_mtp ? 1 : 0);
    for (int i = 0; i < last; i++) {
        int mtp = i >= c->n_layers;
        int full = c->is_full[i];
        EMIT(1, "%slayers.%d.input_layernorm.weight", n->prefix, i);
        EMIT(1, "%slayers.%d.post_attention_layernorm.weight", n->prefix, i);
        if (!mtp) {                        /* mHC lives on the 45 real layers */
            EMIT(1, "%slayers.%d.hc_attn_fn", n->prefix, i);
            EMIT(1, "%slayers.%d.hc_attn_base", n->prefix, i);
            EMIT(1, "%slayers.%d.hc_attn_scale", n->prefix, i);
            EMIT(1, "%slayers.%d.hc_ffn_fn", n->prefix, i);
            EMIT(1, "%slayers.%d.hc_ffn_base", n->prefix, i);
            EMIT(1, "%slayers.%d.hc_ffn_scale", n->prefix, i);
        } else {
            EMIT(1, "%slayers.%d.eh_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.enorm.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.hnorm.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.shared_head.norm.weight", n->prefix, i);
        }
        if (full) {
            EMIT(1, "%slayers.%d.self_attn.q_a_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.q_a_layernorm.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.q_b_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.kv_a_proj_with_mqa.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.kv_a_layernorm.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.kv_b_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.o_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.indexer.wq_b.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.indexer.wk.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.indexer.weights_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.indexer.k_norm.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.indexer.k_norm.bias", n->prefix, i);
            if (c->index_kpool > 1) {
                EMIT(1, "%slayers.%d.self_attn.indexer.index_kpool_compress_ape", n->prefix, i);
                EMIT(1, "%slayers.%d.self_attn.indexer.index_kpool_compress_gate", n->prefix, i);
            }
        } else {
            EMIT(1, "%slayers.%d.self_attn.q_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.k_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.v_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.o_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.g_a_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.g_b_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.q_conv1d.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.k_conv1d.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.v_conv1d.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.f_a_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.f_b_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.b_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.dt_bias", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.A_log", n->prefix, i);
            EMIT(1, "%slayers.%d.self_attn.o_norm.weight", n->prefix, i);
        }
        if (i < c->first_dense) {
            EMIT(1, "%slayers.%d.mlp.gate_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.mlp.up_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.mlp.down_proj.weight", n->prefix, i);
        } else {
            EMIT(1, "%slayers.%d.mlp.gate.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.mlp.gate.e_score_correction_bias", n->prefix, i);
            EMIT(1, "%slayers.%d.mlp.shared_experts.gate_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.mlp.shared_experts.up_proj.weight", n->prefix, i);
            EMIT(1, "%slayers.%d.mlp.shared_experts.down_proj.weight", n->prefix, i);
            /* Routed experts are streamed, not resident: named here so the
             * inventory can prove they are all present and correctly shaped. */
            for (int e = 0; e < c->n_experts; e++) {
                EMIT(1, "%slayers.%d.mlp.experts.%d.gate_proj.weight", n->prefix, i, e);
                EMIT(1, "%slayers.%d.mlp.experts.%d.up_proj.weight", n->prefix, i, e);
                EMIT(1, "%slayers.%d.mlp.experts.%d.down_proj.weight", n->prefix, i, e);
            }
        }
    }
    if (c->vis_layers) {
        EMIT(1, "%spatch_embed.proj.weight", n->visual);
        EMIT(1, "%spatch_embed.proj.bias", n->visual);
        EMIT(1, "%spost_layernorm.weight", n->visual);
        EMIT(1, "%sdownsample.weight", n->visual);
        EMIT(1, "%sdownsample.bias", n->visual);
        EMIT(1, "%smerger.proj.weight", n->visual);
        EMIT(1, "%smerger.post_projection_norm.weight", n->visual);
        EMIT(1, "%smerger.post_projection_norm.bias", n->visual);
        EMIT(1, "%smerger.gate_proj.weight", n->visual);
        EMIT(1, "%smerger.up_proj.weight", n->visual);
        EMIT(1, "%smerger.down_proj.weight", n->visual);
        for (int b = 0; b < c->vis_layers; b++) {
            EMIT(1, "%sblocks.%d.norm1.weight", n->visual, b);
            EMIT(1, "%sblocks.%d.norm2.weight", n->visual, b);
            EMIT(1, "%sblocks.%d.attn.qkv.weight", n->visual, b);
            EMIT(1, "%sblocks.%d.attn.qkv.bias", n->visual, b);
            EMIT(1, "%sblocks.%d.attn.proj.weight", n->visual, b);
            EMIT(1, "%sblocks.%d.attn.proj.bias", n->visual, b);
            EMIT(1, "%sblocks.%d.attn.q_norm.weight", n->visual, b);
            EMIT(1, "%sblocks.%d.attn.k_norm.weight", n->visual, b);
            EMIT(1, "%sblocks.%d.mlp.gate_proj.weight", n->visual, b);
            EMIT(1, "%sblocks.%d.mlp.gate_proj.bias", n->visual, b);
            EMIT(1, "%sblocks.%d.mlp.up_proj.weight", n->visual, b);
            EMIT(1, "%sblocks.%d.mlp.up_proj.bias", n->visual, b);
            EMIT(1, "%sblocks.%d.mlp.down_proj.weight", n->visual, b);
            EMIT(1, "%sblocks.%d.mlp.down_proj.bias", n->visual, b);
        }
    }
#undef EMIT
}

#ifdef GLM53_INVENTORY_MAIN_UNUSED
/* Inventory entry point: prints every tensor the engine would load, in load
 * order. Checked against a real checkpoint's index offline, so a naming
 * mistake surfaces before 180 GB have been converted rather than after. */
static void print_name(void *user, const char *name, int required) {
    (void)user; printf("%s\t%d\n", name, required);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <model_dir>\n", argv[0]); return 2; }
    Cfg c;
    load_cfg(&c, argv[1]);
    Names n = { "model.language_model.", "model.visual." };
    glm53_walk_tensors(&c, &n, print_name, NULL);
    return 0;
}
#endif

/* ================= forward =================
 * Il modello caricato in RAM come f32. Lo streaming degli esperti e la
 * quantizzazione a load time arrivano col modello vero; qui la priorita' e'
 * che i token siano quelli giusti, provati contro l'oracolo. */
#include "delta_attention.h"
#include "sparse_index.h"
#include "vision_tower.h"
#include "kv_image_key.h"

/* Una matrice residente, nel formato in cui conviene tenerla.
 *
 * Il checkpoint porta i densi in BF16 e gli esperti gia' in int4 gs64. Tenere
 * i densi in f32 vuol dire 39 GB di RAM per il 3% dei parametri, quindi qui si
 * quantizzano al volo secondo GLM53_BITS. Il formato 4 e' lo stesso
 * contenitore che scrive tools/convert_glm53.py e che GLM-5.2 usa gia':
 * `nome` U8 con due valori per byte, `nome.qs` F32 con una scala ogni 64
 * colonne. */
typedef struct {
    int fmt;                              /* 0 = f32, 1 = int8 per riga, 4 = int4 gs64,
                                           * 32 = a GGUF matrix (G53_GGML: its blocks in q4, its
                                           * ggml type in gs) */
    const float *f;
    const int8_t *q8;
    const uint8_t *q4;
    const float *s;
    int rows, columns, gs;
    void *vk;                             /* ColiVkTensor*, caricata alla prima uso */
    int resident;                         /* eligible for persistent accelerator wrapping */
    void *metal;                          /* ColiMetalTensor*, created lazily */
    /* the dense weights on the device only (COLI_VK_DENSE_HOST): the tensor it came from
     * (kind 0 load_mat, 1 and 2 the halves absorb_kvb makes of kv_b_proj), to read it back
     * (g53_dho_reload); vk_gone = 1 while the device holds it alone */
    char *vk_name;
    int vk_kind, vk_gone;
    int vk_hgemv;                         /* read per head by the chain's MLA (k_b, v_b): a GGUF's goes up
                                           * dequantized, which that op reads (glm53_chain.h) */
    void *cu; int cu_no;                  /* COLI_CUDA: the device's copy (cu_dense.h), NULL before its
                                           * first use; cu_no once the matrix stays the CPU's */
} Mat;

enum { G53_GGML = 32 };
/* out[S][rows] = W[row0 .. row0+rows) x[S] for a GGUF matrix, on ggml_quants.h */
static void g53_gq(float *out, const Mat *w, const float *x, int S, int row0, int rows) {
    const int64_t rb = gq_row_bytes(w->gs, w->columns);
    if (gq_r16_base(w->gs) >= 0 && row0 % 16) {   /* held interleaved: whole groups of 16 rows */
        fprintf(stderr, "GGUF %s matrix read from row %d, inside a group of 16\n", gq_type_name(w->gs), row0); exit(1);
    }
    ColiTensorView v = { COLI_TENSOR_GGML, COLI_SCALE_NONE, w->q4 + (size_t)row0 * (size_t)rb, NULL,
                         (size_t)rb * (size_t)rows, 0, rows, w->columns, 1, (uint32_t)w->gs, NULL };
    if (coli_ggml_matmul(out, &v, x, S)) {
        fprintf(stderr, "GGUF matmul failed: %s rows of %d\n", gq_type_name(w->gs), w->columns); exit(1);
    }
}

typedef struct {
    /* comune */
    const float *in_ln, *post_ln;
    const float *hc_attn_fn, *hc_attn_base, *hc_attn_scale;
    const float *hc_ffn_fn,  *hc_ffn_base,  *hc_ffn_scale;
    /* KDA */
    Mat kq, kk, kv, ko, kga, kgb, kfa, kfb, kb;
    const float *conv, *dt, *alog, *onorm;
    const float *aexp;                    /* exp(A_log)[heads], once at load: a GGUF holds -exp(A_log) */
    /* MLA + indexer */
    Mat qa, qb, kva, kvb_kt, kvb_v, o, iwq, iwk, iwp, ikpg;
    const float *qa_ln, *kva_ln, *ik_nw, *ik_nb, *ikpa;
    /* FFN */
    Mat dg, du, dd;                       /* denso */
    Mat rg, ru, rd;                       /* router / shared: gate,up,down */
    const float *router, *rbias;
    Mat *eg, *eu, *ed;                    /* esperti routed */
} GLayer;

/* Quello che una conversazione si porta dietro fra un token e il successivo.
 *
 * Senza, generare il token n costa un passaggio su tutti gli n precedenti, e
 * siccome ogni token attraversa 8 esperti per layer, il conto e' n volte il
 * lavoro che serve. Con la cache il passo costa un token.
 *
 * I layer KDA hanno una ricorrenza: lo stato e la finestra della convoluzione
 * sono gia' tutto quello che serve, e non crescono col contesto. I layer DSA
 * invece devono ricordare chiavi e valori di ogni posizione, piu' le chiavi e i
 * gate dell'indexer, perche' una query nuova puo' guardare ovunque dietro di
 * se'. */
typedef struct {
    float *kda_state;                     /* [teste * k * v] */
    float *kda_window;                    /* [3 * proiezione * kernel] */
    float *latent;                        /* [cap][kv_lora]: MLA assorbita */
    float *ikeys, *igates;                /* [cap][dim indexer] */
} GLayerState;

typedef struct {
    GLayerState *layer;
    float *kda_scratch;
    int filled;                           /* posizioni gia' in cache */
    int cap;
    /* the MTP head's drafts (g53_mtp_*): the nextn block's cache from mtp_from (its rows start with the turn's decode,
     * no prefill), the main positions whose (hidden, next token) pair it holds up to mtp_done; the main model's last
     * rows' hidden (hrow, positions hrow_pos..hrow_pos + hrow_n); keep: a verify's rows (2 or 3), the KDA state after each
     * but the last kept (the CUDA chain's on the card, the CPU's in kst[r] / kwin[r], keep_cpu its rows) for a rejected
     * draft */
    GLayerState mtp;
    int mtp_from, mtp_done;
    float *hrow; int hrow_pos, hrow_n;
    int keep, keep_cpu;
    float **kst[2], **kwin[2];
    int mtp_cpu;   /* the head's drafts on the CPU (no chain, or the chain's head declined) */
} GSession;

typedef struct {
    Cfg c;
    shards S;
    const float *embed, *final_norm;
    Mat head;
    GLayer *layer;
    char prefix[64];
    /* Quali layer questo motore possiede davvero. Un segment ne carica un
     * pezzo, e caricare il resto vorrebbe dire tenere in RAM i pesi che sta
     * macinando un'altra macchina. */
    int layer_begin, layer_end;
    int has_io;                           /* embedding e testa: solo agli estremi */
    /* esperti: o residenti (checkpoint f32) o in streaming (container int4) */
    int streaming;
    struct ERef *eref;
    struct LCache *ecache;
    int64_t e_len[6], e_at[6], e_slot;
    int gx;                               /* GGUF experts (st_gguf.h): pieces 0/2/4 gate/up/down of */
    int *gx_t;                            /* each layer's ggml types, gx_t[3 * layer + k] ... */
    int64_t *gx_len;                      /* ... and bytes; no scale pieces (1/3/5 stay empty) */
    int *gx_h;                            /* ... as the slots hold them: interleaved by 16 rows where
                                           * coli_ggml_held_type says so (G53_ILV16=0: the file's) */
    uint64_t clock, ebytes;
    long hits, miss;
    /* Telemetria per la dashboard (#1376 follow-up: Brain e Profile erano
     * vuoti su Flash perche' il motore non emetteva nulla). Tempi di fase
     * cumulativi dall'avvio; il turno ne prende la differenza. */
    double t_attn, t_ffn, t_disk, t_head;
    double t_xissue, t_xcpu, t_xjoin, t_xsum;   /* G53_PHASES: a prompt step's routed experts, issue / CPU share / join / sums */
    uint64_t forwards;
    uint8_t **ehit;                       /* [layer][expert] toccato in questo turno */
    /* torre vision: presente solo se il checkpoint la porta */
    int has_vision;
    ColiVisionTower vision;
    ColiVisionBlock *vblocks;
    /* the MTP head (num_nextn_predict_layers, the checkpoint's layer n_layers): eh_proj [enorm(embed(token)); hnorm(h)],
     * one MLA block with its indexer and MoE (no hyper-connections), shared_head.norm, the model's head. Its routed
     * experts are read the first time a draft picks them, and run on the CPU (g53_mtp_*) */
    struct {
        int on;
        GLayer l;
        Mat eh;
        const float *enorm, *hnorm, *norm;
        unsigned char *loaded;
        int swap, prenorm, cpu_ok;   /* cpu_ok: GLM53_MTP=1, the head drafts on the CPU too (there a draft costs more than it gains on a GB10) */
        float p2;   /* a second draft where the head gives the first this probability or more (GLM53_MTP_P2, 0.95; above 1: none) */
        unsigned long long drafts, accepted, verifies, rollbacks;
        double t_draft, t_part[5];   /* t_part (GLM53_MTP_PROF): eh_proj, the block's attention, its MoE, the head, the verify */
    } mtp;
} GModel;
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
static void glm53_vk_report(const GModel *m, const char *scope);   /* the tier's lines of a run or turn */
#endif
#ifdef COLI_CUDA
/* the CUDA chain (glm53_cuchain.h): the session's KDA state between the host and the device */
static void g53u_sync_host(const GModel *m, const GSession *s);
static void g53u_host_wrote(const GSession *s);
static void g53u_session_gone(const GSession *s);
static int g53u_prefill_rows(GModel *m);
static void g53u_report(void);
static size_t g53u_plan_bytes(const GModel *m, int ctx);
static int g53u_wanted(const GModel *m);
#endif
static int g_g53_mux;   /* serve_mux runs (KV_SLOTS > 1, GLM53_MUX unset or 1): the chains keep places (glm53_chain.h) */
static int g_n_slots;   /* KV_SLOTS (slots_init) */
static int g_g53_places_plan = -1;   /* the places the expert tier left room for (g53_places_plan_bytes), -1 unplanned */
#ifdef COLI_VULKAN
/* the dense chain (glm53_chain.h): the session's KDA state between the host and the device */
static void g53c_sync_host(const GModel *m, const GSession *s);
static void g53c_host_wrote(const GSession *s);
static void g53c_session_gone(const GSession *s);
static void g53c_start(GModel *m);   /* COLI_VK_CHAIN at load: the decision, the fit, the placement */
#endif

/* `want` e' quanti valori legge chi usa il tensore, contati dalla config. Il
 * buffer e' grande quanto dice l'header del file: se dice meno, la prima norma
 * o il router leggerebbero oltre la fine. Di piu' si accetta, come fa
 * deepseek_v4 (GHSA-9gjf): un checkpoint col padding resta buono. */
static const float *load_f32(GModel *m, int64_t want, const char *fmt, ...) {
    char name[512];
    va_list args; va_start(args, fmt); vsnprintf(name, sizeof(name), fmt, args); va_end(args);
    st_tensor *t = st_find(&m->S, name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    if (t->numel < want) {
        fprintf(stderr, "%s: %lld values, the config needs %lld\n", name,
                (long long)t->numel, (long long)want);
        exit(1);
    }
    float *buffer = malloc((size_t)t->numel * sizeof(float));
    if (!buffer) { fprintf(stderr, "OOM on %s\n", name); exit(1); }
    if (st_is_ggml(t->dtype)) {   /* a GGUF tensor in a block type: its rows dequantized */
        const int type = st_ggml_type(t->dtype);
        const int64_t cols = t->shape[t->rank - 1], rows = t->numel / cols, rb = gq_row_bytes(type, cols);
        uint8_t *raw = malloc((size_t)t->nbytes);
        if (!raw || rb < 0) { fprintf(stderr, "%s: cannot read %s rows\n", name, gq_type_name(type)); exit(1); }
        st_pread_full(t->fd, raw, t->nbytes, t->off, name);
        for (int64_t r = 0; r < rows; r++) gq_dequant_row(type, raw + r * rb, buffer + r * cols, cols);
        free(raw);
        return buffer;
    }
    st_read_f32_cap(&m->S, name, buffer, t->numel, 0);
    return buffer;
}

/* Bit dei pesi densi residenti: 4, 8 o 32. Il default e' 4 perche' e' quello
 * che fa stare il modello su una macchina normale; chi vuole la precisione
 * piena la chiede. Gli esperti non passano di qui: arrivano dal disco gia'
 * quantizzati e restano com'erano. */
static int glm53_dense_bits(void) {
    static int cached = 0;
    if (cached) return cached;
    const char *setting = getenv("GLM53_BITS");
    cached = setting ? atoi(setting) : 4;
    if (cached != 4 && cached != 8 && cached != 32) {
        fprintf(stderr, "GLM53_BITS=%s: allowed values are 4, 8, 32\n", setting);
        exit(1);
    }
    return cached;
}

/* Quantizza [rows, columns] f32 in int4 con una scala ogni `gs` colonne.
 * Stessa aritmetica di quant_int4_grouped() in tools/convert_glm53.py, cosi'
 * un peso quantizzato qui e uno quantizzato dal converter sono lo stesso peso. */
static void quantize_i4_grouped(const float *w, uint8_t *q4, float *scale,
                                int rows, int columns, int gs) {
    const int groups = (columns + gs - 1) / gs;
    const int packed = (columns + 1) / 2;
    for (int r = 0; r < rows; r++) {
        const float *row = w + (size_t)r * columns;
        uint8_t *dst = q4 + (size_t)r * packed;
        memset(dst, 0, (size_t)packed);
        for (int g = 0; g < groups; g++) {
            const int start = g * gs;
            const int stop = start + gs < columns ? start + gs : columns;
            float amax = 0.0f;
            for (int c = start; c < stop; c++) {
                const float value = fabsf(row[c]);
                if (value > amax) amax = value;
            }
            float step = amax / 7.0f;
            if (step < 1e-8f) step = 1e-8f;
            scale[(size_t)r * groups + g] = step;
            for (int c = start; c < stop; c++) {
                int level = (int)lrintf(row[c] / step);
                if (level < -8) level = -8;
                if (level > 7) level = 7;
                const uint8_t nibble = (uint8_t)(level + 8);
                if (c & 1) dst[c >> 1] |= (uint8_t)(nibble << 4);
                else       dst[c >> 1] |= nibble;
            }
        }
    }
}

/* Un blocco f32 gia' in memoria, portato alla precisione chiesta. Possiede il
 * buffer: o lo tiene com'e' o lo libera dopo averlo quantizzato. */
static Mat quantize_loaded(float *buffer, int rows, int columns) {
    Mat mat; memset(&mat, 0, sizeof(mat));
    mat.rows = rows; mat.columns = columns; mat.resident = 1;
    const int bits = glm53_dense_bits();
    if (bits == 32) { mat.fmt = 0; mat.f = buffer; return mat; }
    if (bits == 4 && columns % 64 == 0) {
        const int groups = columns / 64;
        uint8_t *packed = malloc((size_t)rows * ((columns + 1) / 2));
        float *step = malloc((size_t)rows * groups * sizeof(float));
        if (!packed || !step) { fprintf(stderr, "OOM quantizing %dx%d\n", rows, columns); exit(1); }
        quantize_i4_grouped(buffer, packed, step, rows, columns, 64);
        free(buffer);
        mat.fmt = 4; mat.q4 = packed; mat.s = step; mat.gs = 64;
        return mat;
    }
    /* int8 per riga: e' anche il ripiego quando le colonne non sono multiple
     * di 64, che capita sulle proiezioni piccole dell'indexer. */
    int8_t *level = malloc((size_t)rows * columns);
    float *step = malloc((size_t)rows * sizeof(float));
    if (!level || !step) { fprintf(stderr, "OOM quantizing %dx%d\n", rows, columns); exit(1); }
    quantize_rows(buffer, level, step, rows, columns, 8);
    free(buffer);
    mat.fmt = 1; mat.q8 = level; mat.s = step;
    return mat;
}

/* Le due forme assorbite di kv_b_proj.
 *
 * MLA comprime chiavi e valori in un latente da kv_lora (512 qui) e li
 * riespande con kv_b_proj. Tenere in cache le chiavi espanse costa
 * teste*qk_nope*2 float per posizione, cioe' 1,39 MB a token su questo
 * modello, undici GB a ottomila token: piu' della macchina.
 *
 * Il latente invece costa 512 float, quarantatre volte meno, e non serve
 * riespanderlo se si piegano le proiezioni nei due estremi. Per una testa h,
 * con W_k e W_v le due meta' del blocco di kv_b_proj:
 *
 *     punteggio_j = q . (W_k c_j) = (W_k^T q) . c_j
 *     uscita      = somma_j a_j (W_v c_j) = W_v (somma_j a_j c_j)
 *
 * A sinistra si moltiplica per ogni posizione in cache, a destra una volta per
 * query. E' un'uguaglianza, non un'approssimazione: cambia solo l'ordine dei
 * prodotti, e con esso quanta memoria serve.
 *
 * Le due matrici si costruiscono qui, da kv_b_proj in f32, e poi passano dallo
 * stesso quantizzatore di tutto il resto. */
static Mat load_mat(GModel *m, int64_t rows, int64_t columns, const char *fmt, ...);
static void absorb_kvb(GModel *m, GLayer *l, const char *name) {
    const Cfg *c = &m->c;
    const int H = c->n_heads, QK = c->qk_nope, V = c->v_head, L = c->kv_lora;
    {   /* a GGUF (llama.cpp's converter split kv_b this same way: k_b = W_k^T per head, v_b = W_v) */
        char kb[512], vb[512];
        const char *at = strstr(name, "kv_b_proj.weight");
        if (at) {
            snprintf(kb, sizeof kb, "%.*sk_b_proj.weight", (int)(at - name), name);
            snprintf(vb, sizeof vb, "%.*sv_b_proj.weight", (int)(at - name), name);
            if (st_find(&m->S, kb) && st_find(&m->S, vb)) {
                l->kvb_kt = load_mat(m, (int64_t)H * L, QK, "%s", kb);
                l->kvb_v = load_mat(m, (int64_t)H * V, L, "%s", vb);
                l->kvb_kt.vk_hgemv = l->kvb_v.vk_hgemv = 1;
                return;
            }
        }
    }
    st_tensor *t = st_find(&m->S, name);
    if (!t) { fprintf(stderr, "missing %s\n", name); exit(1); }
    if (t->numel != (int64_t)H * (QK + V) * L) {
        fprintf(stderr, "%s: %lld values, expected %lld for %d heads\n", name,
                (long long)t->numel, (long long)H * (QK + V) * L, H);
        exit(1);
    }
    float *whole = malloc((size_t)t->numel * sizeof(float));
    float *kt = malloc((size_t)H * L * QK * sizeof(float));
    float *vv = malloc((size_t)H * V * L * sizeof(float));
    if (!whole || !kt || !vv) { fprintf(stderr, "OOM on %s\n", name); exit(1); }
    st_read_f32_cap(&m->S, name, whole, t->numel, 1);

    for (int h = 0; h < H; h++) {
        const float *block = whole + (size_t)h * (QK + V) * L;
        /* W_k^T: [L, QK], da W_k che e' [QK, L] */
        for (int d = 0; d < L; d++)
            for (int i = 0; i < QK; i++)
                kt[((size_t)h * L + d) * QK + i] = block[(size_t)i * L + d];
        /* W_v: [V, L], gia' nel verso giusto, e' una copia di righe */
        memcpy(vv + (size_t)h * V * L, block + (size_t)QK * L,
               (size_t)V * L * sizeof(float));
    }
    free(whole);
    l->kvb_kt = quantize_loaded(kt, H * L, QK);
    l->kvb_v = quantize_loaded(vv, H * V, L);
#ifdef COLI_VULKAN
    l->kvb_kt.vk_name = strdup(name); l->kvb_kt.vk_kind = 1;
    l->kvb_v.vk_name = strdup(name); l->kvb_v.vk_kind = 2;
    if (!l->kvb_kt.vk_name || !l->kvb_v.vk_name) { fprintf(stderr, "OOM on %s\n", name); exit(1); }
#endif
}

/* --- FP8 e4m3 native checkpoint (Sage-S2.1-Flash-FP8, the GLM-5.2-FP8 layout) -----
 * Weights are F8_E4M3 bytes and the block scales are F32 under `name_scale_inv`, one
 * scale per FP8_BLOCK x FP8_BLOCK tile: the dequant is quant.h's, w[o,i] =
 * e4m3_decode(byte) * scale[o/128][i/128]. This engine has no fmt=8 matmul yet
 * (its Mat formats are f32, int8 row and int4 gs64), so the bytes are dequantized
 * once at load into f32 and the existing GLM53_BITS path quantizes them: correctness
 * first, and the f32 peak is one tensor, not the model. Returns a freshly malloc'd
 * buffer of numel floats, or NULL after saying why. */
static float *glm53_load_fp8_f32(GModel *m, const char *name, st_tensor *t) {
    char sc[544];
    st_tensor *s;
    uint8_t *w;
    float *scale, *out;
    int64_t rows, cols, nr, ncol, r, i;
    if (t->rank != 2) { fprintf(stderr, "%s: FP8 weight of rank %d\n", name, t->rank); return NULL; }
    rows = t->shape[0]; cols = t->shape[1];
    if (rows <= 0 || cols <= 0 || t->nbytes != rows * cols) {
        fprintf(stderr, "%s: %lld bytes cannot hold %lld x %lld e4m3\n", name,
                (long long)t->nbytes, (long long)rows, (long long)cols);
        return NULL;
    }
    snprintf(sc, sizeof sc, "%s_scale_inv", name);
    s = st_find(&m->S, sc);
    if (!s || s->dtype != 2) {
        fprintf(stderr, "%s: FP8 needs '%s' as F32 block scales\n", name, sc);
        return NULL;
    }
    nr = (rows + FP8_BLOCK - 1) / FP8_BLOCK;
    ncol = (cols + FP8_BLOCK - 1) / FP8_BLOCK;
    if (s->numel != nr * ncol) {
        fprintf(stderr, "%s: %lld scales, %lld x %lld needed for 128x128 blocks\n", name,
                (long long)s->numel, (long long)nr, (long long)ncol);
        return NULL;
    }
    w = (uint8_t *)malloc((size_t)t->nbytes);
    scale = (float *)malloc((size_t)s->numel * sizeof(float));
    out = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!w || !scale || !out) {
        free(w); free(scale); free(out);
        fprintf(stderr, "OOM on %s\n", name);
        return NULL;
    }
    st_read_raw(&m->S, name, w, 1);
    st_read_f32_cap(&m->S, sc, scale, s->numel, 1);
    for (r = 0; r < rows; r++) {
        const float *row_scale = scale + (r / FP8_BLOCK) * ncol;
        for (i = 0; i < cols; i++)
            out[(size_t)r * cols + i] = e4m3_decode(w[(size_t)r * cols + i]) * row_scale[i / FP8_BLOCK];
    }
    free(w);
    free(scale);
    return out;
}

/* rows x columns e' la forma con cui il forward usa la matrice, contata dalla
 * config: mm() scrive w->rows valori per token e ne legge w->columns. Presa
 * dall'header senza confronto, una riga in piu' scriveva oltre il buffer
 * d'uscita e una colonna in piu' leggeva oltre quello d'ingresso. A differenza
 * di load_f32 la forma deve tornare esatta: piu' colonne spostano ogni riga. */
static Mat load_mat(GModel *m, int64_t rows, int64_t columns, const char *fmt, ...) {
    char name[512];
    va_list args; va_start(args, fmt); vsnprintf(name, sizeof(name), fmt, args); va_end(args);
    st_tensor *t = st_find(&m->S, name);
    if (!t) { fprintf(stderr, "missing matrix %s\n", name); exit(1); }
    Mat mat; memset(&mat, 0, sizeof(mat));

    /* A GGUF matrix (st_gguf.h): its blocks as the file has them, computed by ggml_quants.h.
     * A 3-D one (MLA's per-head k_b / v_b) is its heads' rows one after another. */
    if (st_is_ggml(t->dtype)) {
        const int type = st_ggml_type(t->dtype);
        const int64_t rb = gq_row_bytes(type, columns);
        if (t->shape[t->rank - 1] != columns || rb < 0 || t->nbytes != rb * rows) {
            fprintf(stderr, "%s: %lld bytes of %s, the config needs %lld rows of %lld\n", name,
                    (long long)t->nbytes, gq_type_name(type), (long long)rows, (long long)columns);
            exit(1);
        }
        uint8_t *blocks = malloc((size_t)t->nbytes);
        if (!blocks) { fprintf(stderr, "OOM on %s\n", name); exit(1); }
        st_pread_full(t->fd, blocks, t->nbytes, t->off, name);
        /* its rows interleaved by 16 for the products (coli_ggml_held_type) */
        const int held = coli_ggml_held_type(type, rows, columns, "G53_ILV16");
        if (held != type) {
            const int64_t hb = gq_row_bytes(held, columns);
            uint8_t *p = malloc((size_t)(hb * rows));
            if (!p) { fprintf(stderr, "OOM on %s\n", name); exit(1); }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int64_t g = 0; g < rows / 16; g++)
                gq_r16_pack(held, p + g * 16 * hb, blocks + g * 16 * rb, 16, (int)columns);
            free(blocks);
            blocks = p;
        }
        mat.fmt = G53_GGML; mat.q4 = blocks; mat.gs = held;
        mat.rows = (int)rows; mat.columns = (int)columns; mat.resident = 1;
        return mat;
    }

    /* Gia' quantizzato nel checkpoint: si prende com'e', senza passare per
     * f32. Un giro in f32 costerebbe il picco di RAM che stiamo evitando, e
     * riquantizzare quello che e' gia' quantizzato perde bit per niente. */
    if (t->dtype == 3) {                  /* U8/I8 in st.h: il container int4 */
        char scales[544];
        snprintf(scales, sizeof(scales), "%s.qs", name);
        st_tensor *qs = st_find(&m->S, scales);
        if (!qs) {
            fprintf(stderr, "%s e' int4 ma missing %s\n", name, scales);
            exit(1);
        }
        /* Il contenitore e' piatto: 4.194.304 byte di nibble e 131.072 scale,
         * senza righe ne' colonne scritte da nessuna parte. Va benissimo per
         * gli esperti, che passano dallo streaming e prendono la forma dalla
         * config (moe_inter x hidden, e il down al contrario). Qui invece la
         * forma servirebbe e non c'e': tirarla a indovinare da un solo numero
         * vorrebbe dire calcolare su una matrice trasposta senza accorgersene.
         *
         * Con il converter di oggi questo caso non si presenta, perche' tutto
         * cio' che non e' esperto resta BF16 e la precisione la sceglie
         * GLM53_BITS a load time. Se un domani si quantizzasse anche il resto,
         * la strada e' quella di kimi_k3: la forma la passa il chiamante. */
        const int64_t values = qs->numel * 64;
        if (t->nbytes * 2 != values) {
            fprintf(stderr, "%s: %lld bytes and %lld scales do not form int4 gs64\n",
                    name, (long long)t->nbytes, (long long)qs->numel);
            exit(1);
        }
        if (t->rank != 2) {
            fprintf(stderr, "%s: flat int4 container outside routed experts; "
                            "the shape is not stored in the file and cannot be inferred\n", name);
            exit(1);
        }
        if (t->shape[0] != rows || values != rows * columns) {
            fprintf(stderr, "%s: %lld rows and %lld values, the config needs %lld x %lld\n",
                    name, (long long)t->shape[0], (long long)values,
                    (long long)rows, (long long)columns);
            exit(1);
        }
        mat.rows = (int)rows;
        mat.columns = (int)columns;
        if (mat.columns % 64) {
            fprintf(stderr, "%s: %d columns are not multiples of 64\n", name, mat.columns);
            exit(1);
        }
        uint8_t *packed = malloc((size_t)t->nbytes);
        float *step = malloc((size_t)qs->numel * sizeof(float));
        if (!packed || !step) { fprintf(stderr, "OOM on %s\n", name); exit(1); }
        st_read_raw(&m->S, name, packed, 1);
        st_read_f32_cap(&m->S, scales, step, qs->numel, 1);
        mat.fmt = 4; mat.q4 = packed; mat.s = step; mat.gs = 64; mat.resident = 1;
#ifdef COLI_VULKAN
        if (!(mat.vk_name = strdup(name))) { fprintf(stderr, "OOM on %s\n", name); exit(1); }
#endif
        return mat;
    }

    if (t->dtype == 4) {                  /* F8_E4M3 native: dequant at load, then quantize */
        if (t->rank != 2) { fprintf(stderr, "%s: rank %d, expected 2\n", name, t->rank); exit(1); }
        if (t->shape[0] != rows || t->shape[1] != columns) {
            fprintf(stderr, "%s: %lld x %lld, the config needs %lld x %lld\n", name,
                    (long long)t->shape[0], (long long)t->shape[1],
                    (long long)rows, (long long)columns);
            exit(1);
        }
        float *buffer = glm53_load_fp8_f32(m, name, t);
        if (!buffer) { fprintf(stderr, "cannot dequantize FP8 %s\n", name); exit(1); }
        mat.rows = (int)rows;
        mat.columns = (int)columns;
        mat = quantize_loaded(buffer, mat.rows, mat.columns);
#ifdef COLI_VULKAN
        if (!(mat.vk_name = strdup(name))) { fprintf(stderr, "OOM on %s\n", name); exit(1); }
#endif
        return mat;
    }

    /* a GGUF's per-head MLA halves: [heads][rows][columns], the heads' rows one after another */
    const int heads3 = t->rank == 3 && t->shape[0] * t->shape[1] == rows && t->shape[2] == columns;
    if (t->rank != 2 && !heads3) { fprintf(stderr, "%s: rank %d, expected 2\n", name, t->rank); exit(1); }
    if (!heads3 && (t->shape[0] != rows || t->shape[1] != columns)) {
        fprintf(stderr, "%s: %lld x %lld, the config needs %lld x %lld\n", name,
                (long long)t->shape[0], (long long)t->shape[1],
                (long long)rows, (long long)columns);
        exit(1);
    }
    float *buffer = malloc((size_t)t->numel * sizeof(float));
    if (!buffer) { fprintf(stderr, "OOM on %s\n", name); exit(1); }
    st_read_f32_cap(&m->S, name, buffer, t->numel, 1);
    mat.rows = (int)rows;
    mat.columns = (int)columns;

    mat = quantize_loaded(buffer, mat.rows, mat.columns);
#ifdef COLI_VULKAN
    if (!(mat.vk_name = strdup(name))) { fprintf(stderr, "OOM on %s\n", name); exit(1); }
#endif
    return mat;
}

#ifdef COLI_VULKAN
/* ---- the dense weights on the device only (COLI_VK_DENSE_HOST; docs/vulkan.md) -----
 * With the dense part on the device (the chain, or the per-matrix path), every resident
 * matrix is uploaded once the device is open and its host copy is given back, before the
 * expert cache sizes itself from the free memory (expert_cache_init), so that RAM goes to
 * the experts. mv and mm multiply a matrix the device holds alone by that copy (f32 as
 * bf16 or f16 where that holds it exactly, else fmt 10, as the chain uploads it);
 * anything else that reads it (mv_rows, mm_rows, a parallel region, a lost device) reads
 * it back from the checkpoint first:
 * load_mat, or absorb_kvb for kv_b's two halves, with the GLM53_BITS of the load, so the
 * same bytes; the copy stays from there on. */
static GModel *g_g53_dho_model;
static pthread_mutex_t g_g53_dho_mx = PTHREAD_MUTEX_INITIALIZER;
/* y = x W^T for S rows on the device by w's copy, uploaded first if it is not up (f32 as
 * coli_vk_matmul_f32 holds it: bf16 or f16 where exact); 0 = the CPU computes. */
static int g53_vk_matmul(const Mat *wc, float *out, const float *x, int S) {
    Mat *w = (Mat *)wc;
    if (w->fmt == 0) return coli_vk_matmul_f32((ColiVkTensor **)&w->vk, out, x, w->f, S, w->columns, w->rows);
    return coli_vk_matmul((ColiVkTensor **)&w->vk, out, x, w->fmt == 4 ? (const void *)w->q4 : (const void *)w->q8, w->s,
                          w->fmt, S, w->columns, w->rows, w->fmt == 4 ? w->gs : 0);
}
static size_t g53_host_bytes(const Mat *w) {
    const size_t r = (size_t)w->rows, cl = (size_t)w->columns;
    if (w->fmt == 0) return r * cl * 4;
    if (w->fmt == 1) return r * cl + r * 4;
    return r * ((cl + 1) / 2) + r * ((cl + w->gs - 1) / w->gs) * 4;
}
static void g53_dho_reload(Mat *w) {
    pthread_mutex_lock(&g_g53_dho_mx);
    if (__atomic_load_n(&w->vk_gone, __ATOMIC_ACQUIRE)) {
        GModel *m = g_g53_dho_model;
        if (!m || !w->vk_name) { fprintf(stderr, "[VK] glm53: a dense matrix the device held alone cannot be read back\n"); exit(1); }
        Mat n;
        if (w->vk_kind == 0) n = load_mat(m, w->rows, w->columns, "%s", w->vk_name);
        else {
            GLayer tmp; memset(&tmp, 0, sizeof tmp);
            absorb_kvb(m, &tmp, w->vk_name);
            Mat *other = w->vk_kind == 1 ? &tmp.kvb_v : &tmp.kvb_kt;
            n = w->vk_kind == 1 ? tmp.kvb_kt : tmp.kvb_v;
            free((void *)other->f); free((void *)other->q8); free((void *)other->q4); free((void *)other->s);
            free(other->vk_name);
        }
        if (n.fmt != w->fmt || n.rows != w->rows || n.columns != w->columns || n.gs != w->gs) {
            fprintf(stderr, "[VK] glm53: %s came back from disk in another form (fmt %d, was %d)\n", w->vk_name, n.fmt, w->fmt);
            exit(1);
        }
        w->f = n.f; w->q8 = n.q8; w->q4 = n.q4; w->s = n.s;
        free(n.vk_name);
        __atomic_store_n(&w->vk_gone, 0, __ATOMIC_RELEASE);
        coli_vk_dense_host_reloaded(g53_host_bytes(w));
    }
    pthread_mutex_unlock(&g_g53_dho_mx);
}
static int g53_dho_gone(const Mat *w) { return __atomic_load_n(&w->vk_gone, __ATOMIC_ACQUIRE); }
/* The device's copy of a matrix it holds alone: 0 = the CPU computes (after a read-back). */
static int g53_dho_matmul(const Mat *w, float *out, const float *x, int S) {
    if (omp_in_parallel() || !w->vk || coli_vk_tensor_dev((const ColiVkTensor *)w->vk)) return 0;
    return g53_vk_matmul(w, out, x, S);   /* the host copy is gone: the device's is up */
}
#endif

/* Come mv ma su un blocco di righe contigue: serve alle matrici che tengono
 * una testa dopo l'altra in un unico tensore. */
static void mv_rows(float *out, const Mat *w, const float *x, int row0, int rows) {
#ifdef COLI_VULKAN
    if (g53_dho_gone(w)) g53_dho_reload((Mat *)w);
#endif
    switch (w->fmt) {
    case G53_GGML: g53_gq(out, w, x, 1, row0, rows); break;
    case 4: {
        const int packed = (w->columns + 1) / 2, groups = w->columns / w->gs;
        matmul_i4_grouped(out, x, w->q4 + (size_t)row0 * packed,
                          w->s + (size_t)row0 * groups, 1, w->columns, rows, w->gs);
        break;
    }
    case 1:
        matmul_q(out, x, w->q8 + (size_t)row0 * w->columns, w->s + row0,
                 1, w->columns, rows);
        break;
    default:
        matmul(out, x, w->f + (size_t)row0 * w->columns, 1, w->columns, rows);
        break;
    }
}

/* out[rows] = W x, con W in layout [rows, columns] come transformers.
 *
 * Con COLI_VK=1 le matrici RESIDENTI passano dal backend Vulkan: si caricano
 * sul device alla prima chiamata e restano li'. Gli esperti no, e non e' una
 * dimenticanza: arrivano dal disco a ogni uso, quindi caricarli costerebbe
 * quanto leggerli e il device non ci guadagnerebbe niente. Quelli vogliono un
 * livello residente in VRAM, che e' un'altra cosa.
 *
 * Il campo `vk` e' una cache dentro a una matrice che il resto del codice
 * tratta come sola lettura: da qui il cast, che riguarda solo lui. */
#ifdef COLI_CUDA
/* a resident matrix on the tier's CUDA device (cu_dense.h): 1 done there */
static int g53_cu_mm(const Mat *w, float *out, const float *x, int S) {
    if (!w->resident || !g_cud.on) return 0;
    const void *d = w->fmt == 0 ? (const void *)w->f : w->fmt == 1 ? (const void *)w->q8 : (const void *)w->q4;
    return cud_mm(&((Mat *)w)->cu, &((Mat *)w)->cu_no, out, x, S, w->fmt == G53_GGML ? 100 + w->gs : w->fmt, d, w->s,
                  w->rows, w->columns, w->gs);
}
#endif
static void mv(float *out, const Mat *w, const float *x) {
#ifdef COLI_CUDA
    if (g53_cu_mm(w, out, x, 1)) return;
#endif
#ifdef COLI_METAL
    if (g_metal_ready && w->resident && (w->fmt == 1 || w->fmt == 4)) {
        Mat *mutable_w = (Mat *)w;
        if (coli_metal_matmul((ColiMetalTensor **)&mutable_w->metal, out, x,
                              w->fmt == 4 ? (const void *)w->q4 : (const void *)w->q8,
                              w->s, w->fmt, 1, w->columns, w->rows, w->gs))
            return;
    }
#endif
#ifdef COLI_VULKAN
    if (g53_dho_gone(w)) {
        if (g53_dho_matmul(w, out, x, 1)) return;
        g53_dho_reload((Mat *)w);
    }
    if (g_vk_dense && w->resident && (w->fmt == 0 || w->fmt == 1 || w->fmt == 4) && G53_VK_MAY(w)) {
        if (g53_vk_matmul(w, out, x, 1)) return;
    }
#endif
    switch (w->fmt) {
    case G53_GGML: g53_gq(out, w, x, 1, 0, w->rows); break;
    case 4: matmul_i4_grouped(out, x, w->q4, w->s, 1, w->columns, w->rows, w->gs); break;
    case 1: matmul_q(out, x, w->q8, w->s, 1, w->columns, w->rows); break;
    default: matmul(out, x, w->f, 1, w->columns, w->rows); break;
    }
}

/* mv for S rows at once: out[S, rows] = x[S, columns] W^T. The kernels compute
 * each (row, output) pair exactly as the one-row call does, so every token
 * gets the same bits as S separate mv calls. What changes is the traffic: W is
 * read once for the whole batch instead of once per token, which is the whole
 * cost of a prefill, since at one token the dense matrices are bandwidth-bound.
 * A matrix on the Vulkan device takes the S rows in one call (the backend's GEMM);
 * Metal keeps the per-row path it already has. */
static void mm(float *out, const Mat *w, const float *x, int S) {
#ifdef COLI_CUDA
    if (g53_cu_mm(w, out, x, S)) return;
#endif
    if (w->fmt == G53_GGML) { g53_gq(out, w, x, S, 0, w->rows); return; }   /* GGUF: all S rows at once */
    int gpu = 0;
#ifdef COLI_METAL
    gpu |= g_metal_ready && w->resident && (w->fmt == 1 || w->fmt == 4);
#endif
#ifdef COLI_VULKAN
    if (S > 1 && g53_dho_gone(w)) {   /* the device holds it alone: S rows there, else row by row (mv reads it back) */
        if (g53_dho_matmul(w, out, x, S)) return;
        for (int t = 0; t < S; t++) mv(out + (size_t)t * w->rows, w, x + (size_t)t * w->columns);
        return;
    }
    if (S > 1 && g_vk_dense && w->resident && (w->fmt == 0 || w->fmt == 1 || w->fmt == 4) && G53_VK_MAY(w)) {
        if (g53_vk_matmul(w, out, x, S)) return;
    }
    gpu |= g_vk_dense && w->resident && (w->fmt == 0 || w->fmt == 1 || w->fmt == 4) && G53_VK_MAY(w);
#endif
    if (S == 1 || gpu) {
        for (int t = 0; t < S; t++)
            mv(out + (size_t)t * w->rows, w, x + (size_t)t * w->columns);
        return;
    }
    switch (w->fmt) {
    case 4: matmul_i4_grouped(out, x, w->q4, w->s, S, w->columns, w->rows, w->gs); break;
    case 1: matmul_q(out, x, w->q8, w->s, S, w->columns, w->rows); break;
    default: matmul(out, x, w->f, S, w->columns, w->rows); break;
    }
}

/* mv_rows for S rows: out[S, rows] from x[S, columns] and W's rows
 * [row0, row0 + rows). */
static void mm_rows(float *out, const Mat *w, const float *x, int S, int row0, int rows) {
#ifdef COLI_VULKAN
    if (g53_dho_gone(w)) g53_dho_reload((Mat *)w);
#endif
    switch (w->fmt) {
    case G53_GGML: g53_gq(out, w, x, S, row0, rows); break;
    case 4: {
        const int packed = (w->columns + 1) / 2, groups = w->columns / w->gs;
        matmul_i4_grouped(out, x, w->q4 + (size_t)row0 * packed,
                          w->s + (size_t)row0 * groups, S, w->columns, rows, w->gs);
        break;
    }
    case 1:
        matmul_q(out, x, w->q8 + (size_t)row0 * w->columns, w->s + row0,
                 S, w->columns, rows);
        break;
    default:
        matmul(out, x, w->f + (size_t)row0 * w->columns, S, w->columns, rows);
        break;
    }
}

static void rms(float *out, const float *x, const float *w, int n, float eps) {
    float square = 0.0f;
    for (int i = 0; i < n; i++) square += x[i] * x[i];
    float inverse = 1.0f / sqrtf(square / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inverse * w[i];
}

static void layer_norm(float *out, const float *x, const float *w, const float *b,
                       int n, float eps) {
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    float variance = 0.0f;
    for (int i = 0; i < n; i++) variance += (x[i] - mean) * (x[i] - mean);
    variance /= n;
    float inverse = 1.0f / sqrtf(variance + eps);
    for (int i = 0; i < n; i++) out[i] = (x[i] - mean) * inverse * w[i] + (b ? b[i] : 0.0f);
}

static float sigmoidf_(float x) {
    return x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x));
}
static float siluf_(float x) { return x / (1.0f + expf(-x)); }

/* The router's logits, out[t * E + e] = w[e] . x[t], each dot summed over d in order from 0 as
 * the one-at-a-time loop did (the same bits: a lane of a vector or one of eight sums is that
 * loop's chain). That loop ran on one thread and waited on every add: 0.5-0.8 ms a token and a
 * layer (288 x 4096), 21 ms of a decode token over 42 layers and 211 s of a 9870-token prompt.
 * A prompt's tokens go by blocks of 8 transposed, so one weight meets 8 tokens at once; a few
 * tokens, 8 experts a task, eight independent sums. */
/* a chain's router logits for the rows ffn_layer_ex is given and the next layer's for a decode
 * row (glm53_cuchain.h, G53_CUDA_GATE): set around its call, NULL otherwise */
static const float *g_g53_pre_scores;
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
static const float *g_g53_next_scores;
#endif
#define G53_RB 8
static void g53_router_dots(const float *w, int E, int D, const float *x, int T, float *out) {
    if (T >= G53_RB) {
        const int nb = (T + G53_RB - 1) / G53_RB;
        float *xt = malloc((size_t)nb * D * G53_RB * sizeof(float));   /* xt[b][d][j]: token b*8+j's d, 0 past T */
        if (xt) {
            #pragma omp parallel for schedule(static)
            for (int b = 0; b < nb; b++)
                for (int d = 0; d < D; d++)
                    for (int j = 0; j < G53_RB; j++) {
                        const int t = b * G53_RB + j;
                        xt[((size_t)b * D + d) * G53_RB + j] = t < T ? x[(size_t)t * D + d] : 0.0f;
                    }
            #pragma omp parallel for schedule(static) collapse(2)
            for (int e = 0; e < E; e++)
                for (int b = 0; b < nb; b++) {
                    const float *we = w + (size_t)e * D, *xb = xt + (size_t)b * D * G53_RB;
                    float acc[G53_RB] = {0};
                    for (int d = 0; d < D; d++) {
                        const float wv = we[d];
                        for (int j = 0; j < G53_RB; j++) acc[j] += wv * xb[(size_t)d * G53_RB + j];
                    }
                    for (int j = 0; j < G53_RB; j++) { const int t = b * G53_RB + j; if (t < T) out[(size_t)t * E + e] = acc[j]; }
                }
            free(xt);
            return;
        }
    }
    const int ng = (E + G53_RB - 1) / G53_RB;
    #pragma omp parallel for schedule(static) collapse(2) if (T * ng > 4)
    for (int t = 0; t < T; t++)
        for (int g = 0; g < ng; g++) {
            const float *row = x + (size_t)t * D;
            const int e0 = g * G53_RB;
            float *o = out + (size_t)t * E + e0;
            if (E - e0 < G53_RB) {
                for (int e = e0; e < E; e++) {
                    const float *we = w + (size_t)e * D;
                    float sum = 0.0f;
                    for (int d = 0; d < D; d++) sum += we[d] * row[d];
                    o[e - e0] = sum;
                }
                continue;
            }
            const float *w0 = w + (size_t)e0 * D;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int d = 0; d < D; d++) {
                const float xd = row[d];
                s0 += w0[d] * xd;                 s1 += w0[(size_t)D + d] * xd;
                s2 += w0[2 * (size_t)D + d] * xd; s3 += w0[3 * (size_t)D + d] * xd;
                s4 += w0[4 * (size_t)D + d] * xd; s5 += w0[5 * (size_t)D + d] * xd;
                s6 += w0[6 * (size_t)D + d] * xd; s7 += w0[7 * (size_t)D + d] * xd;
            }
            o[0] = s0; o[1] = s1; o[2] = s2; o[3] = s3; o[4] = s4; o[5] = s5; o[6] = s6; o[7] = s7;
        }
}

/* SwiGLU clampata: il gate ha solo il tetto, up e' limitato da entrambi i lati.
 * Vale sia per l'MLP denso che per gli esperti -- il testo di GLM-5.3 NON usa
 * la SiLU semplice, ed e' un errore che darebbe un modello che parla bene e
 * sbaglia. */
static void swiglu_clamped(float *gate, const float *up, int n, float limit) {
    for (int i = 0; i < n; i++) {
        float g = gate[i] > limit ? limit : gate[i];
        float u = up[i] < -limit ? -limit : (up[i] > limit ? limit : up[i]);
        gate[i] = siluf_(g) * u;
    }
}

static void mlp3(float *out, const float *x, const Mat *g, const Mat *u, const Mat *d,
                 float limit, float *sg, float *su) {
    mv(sg, g, x); mv(su, u, x);
    swiglu_clamped(sg, su, g->rows, limit);
    mv(out, d, sg);
}

/* mlp3 for S rows: sg and su hold S * g->rows floats each. */
static void mlp3_rows(float *out, const float *x, int S, const Mat *g, const Mat *u,
                      const Mat *d, float limit, float *sg, float *su) {
    mm(sg, g, x, S); mm(su, u, x, S);
    for (int t = 0; t < S; t++)
        swiglu_clamped(sg + (size_t)t * g->rows, su + (size_t)t * g->rows, g->rows, limit);
    mm(out, d, sg, S);
}

/* ---------- KDA: proiezioni, gate, ricorrenza ---------- */
static void kda_layer(const Cfg *c, const GLayer *l, const float *x, int tokens,
                      float *out, float *state, float *window, float *scratch) {
    const int P = c->kda_proj, H = c->kda_heads, D = c->kda_hd;
    const size_t T = (size_t)tokens;
    /* Every projection reads only its own token's row, so they all run
     * batched over the block; only the recurrence walks token by token. */
    float *q = malloc(T * P * sizeof(float));
    float *k = malloc(T * P * sizeof(float));
    float *v = malloc(T * P * sizeof(float));
    float *low = malloc(T * D * sizeof(float));
    float *decay = malloc(T * P * sizeof(float));
    float *beta = malloc(T * H * sizeof(float));
    float *gate = malloc(T * P * sizeof(float));
    float *normed = malloc(T * P * sizeof(float));
    float *qkv = malloc((size_t)3 * P * sizeof(float));
    float *core = malloc((size_t)P * sizeof(float));
    if (!q || !k || !v || !low || !decay || !beta || !gate || !normed || !qkv || !core) {
        fprintf(stderr, "OOM in KDA\n"); exit(1);
    }
    mm(q, &l->kq, x, tokens);
    mm(k, &l->kk, x, tokens);
    mm(v, &l->kv, x, tokens);
    /* decadimento: gate_lower_bound * sigmoid(exp(A_log[h]) * (W_fb W_fa x + dt_bias)) */
    mm(low, &l->kfa, x, tokens);
    mm(decay, &l->kfb, low, tokens);
    mm(beta, &l->kb, x, tokens);
    /* il gate low-rank dell'uscita: stessa forma, altri pesi */
    mm(low, &l->kga, x, tokens);
    mm(gate, &l->kgb, low, tokens);
    for (size_t t = 0; t < T; t++) {
        float *dk = decay + t * P, *bt = beta + t * H;
        for (int h = 0; h < H; h++)
            for (int d = 0; d < D; d++) {
                int i = h * D + d;
                dk[i] = c->gate_lb * sigmoidf_(l->aexp[h] * (dk[i] + l->dt[i]));
            }
        for (int h = 0; h < H; h++) bt[h] = sigmoidf_(bt[h]);
        memcpy(qkv, q + t * P, (size_t)P * sizeof(float));
        memcpy(qkv + P, k + t * P, (size_t)P * sizeof(float));
        memcpy(qkv + 2 * P, v + t * P, (size_t)P * sizeof(float));
        coli_kda_step(core, state, window, qkv, l->conv, dk, bt,
                      H, D, D, c->conv_k, 1e-6f, scratch);
        /* uscita: RMSNorm per testa, pesata da o_norm, moltiplicata dal gate
         * low-rank, poi la proiezione di uscita (dopo il ciclo, in blocco). */
        const float *gt = gate + t * P;
        for (int h = 0; h < H; h++) {
            const float *src = core + (size_t)h * D;
            float *dst = normed + t * P + (size_t)h * D;
            float square = 0.0f;
            for (int d = 0; d < D; d++) square += src[d] * src[d];
            float inverse = 1.0f / sqrtf(square / D + c->eps);
            for (int d = 0; d < D; d++)
                dst[d] = src[d] * inverse * l->onorm[d] * sigmoidf_(gt[(size_t)h * D + d]);
        }
    }
    mm(out, &l->ko, normed, tokens);
    free(core); free(qkv); free(normed); free(gate); free(beta); free(decay);
    free(low); free(v); free(k); free(q);
}

/* ---------- MLA + indexer con k-pool ---------- */
/* mla_layer with the rows before `from` not in the cache (the MTP head's block: its rows start with a turn's decode) */
static void mla_layer_from(const Cfg *c, const GLayer *l, const float *x, int tokens,
                           float *out, GLayerState *st, int base, int from) {
    const int H = c->n_heads, QK = c->qk_nope, V = c->v_head;
    const int IH = c->index_nh, ID = c->index_hd;
    const int seen = base + tokens;
    float *qa = malloc((size_t)tokens * c->q_lora * sizeof(float));
    const int L = c->kv_lora;
    float *queries = malloc((size_t)tokens * H * QK * sizeof(float));
    float *absorbed = malloc((size_t)tokens * H * L * sizeof(float));
    float *latent = st->latent;           /* tutto il prefisso, non solo i nuovi */
    float *iq = malloc((size_t)tokens * IH * ID * sizeof(float));
    float *ik = st->ikeys;
    float *gates = st->igates;
    float *head_w = malloc((size_t)tokens * IH * sizeof(float));
    unsigned char *valid = malloc((size_t)seen);
    if (from > base) from = base;
    if (from < 0) from = 0;
    memset(valid, 0, (size_t)from);
    memset(valid + from, 1, seen > from ? (size_t)(seen - from) : 0);

    /* Le proiezioni leggono solo la riga del proprio token: tutte in blocco. */
    mm(qa, &l->qa, x, tokens);
    for (int t = 0; t < tokens; t++) {
        float *qn = qa + (size_t)t * c->q_lora;
        rms(qn, qn, l->qa_ln, c->q_lora, c->eps);
    }
    mm(queries, &l->qb, qa, tokens);
    mm(latent + (size_t)base * L, &l->kva, x, tokens);
    for (int t = 0; t < tokens; t++) {
        float *here = latent + (size_t)(base + t) * L;
        rms(here, here, l->kva_ln, L, c->eps);
    }
    /* la query entra nello spazio del latente una volta per testa, invece
     * che il latente nello spazio della query una volta per posizione; in
     * blocco, una testa alla volta, raccogliendo la sua fetta di ogni token */
    {
        float *qh = malloc((size_t)tokens * QK * sizeof(float));
        float *ah = malloc((size_t)tokens * L * sizeof(float));
        if (!qh || !ah) { fprintf(stderr, "OOM in MLA\n"); exit(1); }
        for (int h = 0; h < H; h++) {
            for (int t = 0; t < tokens; t++)
                memcpy(qh + (size_t)t * QK, queries + ((size_t)t * H + h) * QK,
                       (size_t)QK * sizeof(float));
            mm_rows(ah, &l->kvb_kt, qh, tokens, h * L, L);
            for (int t = 0; t < tokens; t++)
                memcpy(absorbed + ((size_t)t * H + h) * L, ah + (size_t)t * L,
                       (size_t)L * sizeof(float));
        }
        free(ah); free(qh);
    }
    /* indexer: le query vengono dal q_a normalizzato, le chiavi dall'hidden
     * con LayerNorm (con bias), e i pesi per testa sono scalati da IH^-0.5 */
    mm(iq, &l->iwq, qa, tokens);
    mm(ik + (size_t)base * ID, &l->iwk, x, tokens);
    for (int t = 0; t < tokens; t++) {
        float *kraw = ik + (size_t)(base + t) * ID;
        layer_norm(kraw, kraw, l->ik_nw, l->ik_nb, ID, 1e-5f);
    }
    mm(gates + (size_t)base * ID, &l->ikpg, x, tokens);
    mm(head_w, &l->iwp, x, tokens);
    for (int t = 0; t < tokens; t++)
        for (int h = 0; h < IH; h++) head_w[(size_t)t * IH + h] /= sqrtf((float)IH);

    const int width = coli_sparse_index_width(c->index_topk, c->index_kpool, c->index_kpool_tail);
    int *selected = malloc((size_t)tokens * width * sizeof(int));
    if (coli_sparse_index_select_range(selected, iq, ik, gates, head_w, l->ikpa, valid,
                                       seen, IH, ID, c->index_kpool, c->index_topk,
                                       c->index_kpool_tail, base, seen)) {
        fprintf(stderr, "indexer selection failed\n"); exit(1);
    }
    /* GLM53_DUMP_INDEX=1 stampa le righe scelte dall'indexer: e' il primo
     * posto da guardare quando il motore diverge solo su certe lunghezze. */
    if (getenv("GLM53_DUMP_INDEX")) {
        for (int t = 0; t < tokens; t++) {
            fprintf(stderr, "index q=%d ->", base + t);
            for (int i = 0; i < width; i++) fprintf(stderr, " %d", selected[(size_t)t * width + i]);
            fprintf(stderr, "\n");
        }
    }
    /* Attenzione nello spazio del latente. La scala resta 1/sqrt(qk_nope):
     * il prodotto e' lo stesso numero di prima, calcolato in un altro ordine. */
    /* La media pesata dei latenti e' per token e per testa; le due
     * proiezioni che la seguono (kvb_v per testa, poi o) vanno in blocco. */
    float *pooled = malloc((size_t)tokens * H * L * sizeof(float));
    unsigned char *attended = malloc((size_t)tokens * H);
    float *score = malloc((size_t)width * sizeof(float));
    if (!pooled || !attended || !score) { fprintf(stderr, "OOM in MLA\n"); exit(1); }
    const float scale = 1.0f / sqrtf((float)QK);
    for (int t = 0; t < tokens; t++) {
        const int *chosen = selected + (size_t)t * width;
        for (int h = 0; h < H; h++) {
            const float *q = absorbed + ((size_t)t * H + h) * L;
            float *pool = pooled + ((size_t)t * H + h) * L;
            float top = -INFINITY;
            int used = 0;
            for (int i = 0; i < width; i++) {
                const int at = chosen[i];
                if (at < 0 || at >= seen) continue;
                const float *c_j = latent + (size_t)at * L;
                float dot = 0.0f;
                for (int d = 0; d < L; d++) dot += q[d] * c_j[d];
                score[used] = dot * scale;
                if (score[used] > top) top = score[used];
                used++;
            }
            memset(pool, 0, (size_t)L * sizeof(float));
            attended[(size_t)t * H + h] = used > 0;
            if (!used) continue;
            double total = 0.0;
            for (int i = 0; i < used; i++) { score[i] = expf(score[i] - top); total += score[i]; }
            int seen_slot = 0;
            for (int i = 0; i < width; i++) {
                const int at = chosen[i];
                if (at < 0 || at >= seen) continue;
                const float weight = (float)(score[seen_slot++] / total);
                const float *c_j = latent + (size_t)at * L;
                for (int d = 0; d < L; d++) pool[d] += weight * c_j[d];
            }
        }
    }
    float *context = malloc((size_t)tokens * H * V * sizeof(float));
    float *ph = malloc((size_t)tokens * L * sizeof(float));
    float *vh = malloc((size_t)tokens * V * sizeof(float));
    if (!context || !ph || !vh) { fprintf(stderr, "OOM in MLA\n"); exit(1); }
    for (int h = 0; h < H; h++) {
        for (int t = 0; t < tokens; t++)
            memcpy(ph + (size_t)t * L, pooled + ((size_t)t * H + h) * L, (size_t)L * sizeof(float));
        mm_rows(vh, &l->kvb_v, ph, tokens, h * V, V);
        for (int t = 0; t < tokens; t++) {
            float *result = context + (size_t)t * H * V + (size_t)h * V;
            if (attended[(size_t)t * H + h])
                memcpy(result, vh + (size_t)t * V, (size_t)V * sizeof(float));
            else
                memset(result, 0, (size_t)V * sizeof(float));   /* nessuna posizione: zero, come prima */
        }
    }
    mm(out, &l->o, context, tokens);
    free(vh); free(ph); free(score); free(attended); free(pooled);

    free(context); free(selected); free(valid); free(head_w);
    free(iq); free(absorbed); free(queries); free(qa);
}
static void mla_layer(const Cfg *c, const GLayer *l, const float *x, int tokens,
                      float *out, GLayerState *st, int base) {
    mla_layer_from(c, l, x, tokens, out, st, base, 0);
}

/* ---------- FFN: denso oppure MoE ---------- */
/* ================= streaming degli esperti =================
 *
 * 288 esperti per 42 layer sparsi, 14,2 MB l'uno in int4 gs64: 171 GB, che
 * stanno su disco e non in RAM. Per ogni token se ne toccano 8 per layer, e la
 * stessa manciata torna spesso, quindi ogni layer tiene una cache LRU di slot
 * e il resto arriva con una lettura quando serve.
 *
 * Uno slot e' un blocco unico che contiene i sei pezzi dell'esperto nell'ordine
 * in cui li vuole il calcolo. Le Mat che ne escono puntano dentro allo slot,
 * cosi' il codice del MoE non sa da dove arrivi il peso e resta quello di
 * prima. */
/* Slot per layer chiesti dalla riga di comando; 0 = decide il budget misurato. */
static int g_cap_override = 0;

#define GLM53_EXPERT_PIECES 6

typedef struct ERef {
    int fd[GLM53_EXPERT_PIECES];
    int64_t off[GLM53_EXPERT_PIECES];
    int contig;                           /* i sei pezzi sono consecutivi in un file */
} ERef;

/* I sei pezzi non sono adiacenti nel file, ma non devono esserlo nemmeno in
 * memoria: expert_mats ci costruisce sopra solo tre viste in sola lettura. */
typedef struct {
    int eid;
    uint8_t *piece[GLM53_EXPERT_PIECES];
    uint8_t *own;
    size_t own_len;
    int own_al;                           /* own came from posix_memalign: compat_aligned_free */
    int metal_registered;
    int cu_pinned;                        /* own page-locked for the CUDA tier's copies (G53_SLOT_PIN) */
    uint64_t used;
    uint8_t *vk_rows;                     /* a GGUF expert held interleaved: the file's rows for the
                                           * Vulkan tier while it reads them (glm53_slot_src) */
    int pin;                              /* the Vulkan tier's holds (glm53_vk_load_batch to glm53_vk_unhold): the
                                           * device may be reading the slot, so it is no victim (#3429) */
} Slot;
typedef struct LCache { Slot *s; int n, cap; } LCache;
/* the slots a read may take: the layer's, less those the Vulkan tier holds (at least 1) */
static int g53_room(const LCache *cache) {
    int held = 0;
    for (int j = 0; j < cache->n; j++) held += cache->s[j].pin > 0;
    return cache->cap - held > 1 ? cache->cap - held : 1;
}
static void g53_slot_free(Slot *s) {
#ifdef COLI_CUDA
    if (s->cu_pinned && s->own) coli_cuda_host_unregister(s->own);
    s->cu_pinned = 0;
#endif
    if (s->own_al) compat_aligned_free(s->own); else free(s->own);
    s->own = NULL; s->own_al = 0;
}
/* G53_SLOT_PIN (on, the CUDA tier): a RAM cache slot's memory page-locked at its first allocation, so that a
 * prompt's cold expert in a GGUF block format goes up from it by the copy engine (the tier's tensor_upload_rows)
 * where it was copied into a host image and that image copied through the driver's staging. The same bytes. */
static int g53_slot_pin_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("G53_SLOT_PIN"); on = !(e && *e == '0'); }
    return on;
}
/* O_DIRECT for the routed experts' reads (G53_DIRECT=0: through the page cache, as before).
 * An expert read from the disk is wanted once, and a buffered read is copied into the page
 * cache and out again. With the RAM given to the tier's host pool the cache has no room to
 * keep it either: GLM-5.3-Flash UD-IQ2_XXS on 62 GB, a 128-token turn read 22.5 GB, kswapd
 * reclaimed 23 GB of it and 21 GB came back as refaults, and the compaction this keeps up
 * migrated the engine's pages under its threads (a TLB shootdown on every core each time). */
static int g53_direct(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("G53_DIRECT"); on = e && *e ? atoi(e) != 0 : 1; }
    return on;
}

/* Lunghezze e posizioni dei sei pezzi dentro allo slot. Gate e up sono
 * [moe_inter, hidden], down e' [hidden, moe_inter]: stessi byte, forme
 * scambiate. */
/* The bytes of piece p of an expert of `layer`: the container's are the same everywhere, a
 * GGUF types its experts per layer. */
static inline int64_t e_len_at(const GModel *m, int layer, int p) {
    return m->gx ? ((p & 1) ? 0 : m->gx_len[3 * layer + p / 2]) : m->e_len[p];
}
/* 1 when the slots hold a GGUF layer's experts interleaved: they own their bytes (no mapped
 * view of the file), and the device tier reads the file's rows back. */
static inline int g53_gx_ilv(const GModel *m, int layer) {
    for (int k = 0; m->gx && k < 3; k++) if (m->gx_h[3 * layer + k] != m->gx_t[3 * layer + k]) return 1;
    return 0;
}

static void expert_geometry(GModel *m) {
    const int64_t hidden = m->c.hidden, inter = m->c.moe_inter;
    if (m->gx) {   /* a GGUF: slots of the largest layer's experts */
        const Cfg *c = &m->c;
        static const char *k3[3] = {"gate_proj.weight", "up_proj.weight", "down_proj.weight"};
        m->gx_t = calloc((size_t)c->n_layers * 3, sizeof(int));
        m->gx_h = calloc((size_t)c->n_layers * 3, sizeof(int));
        m->gx_len = calloc((size_t)c->n_layers * 3, sizeof(int64_t));
        if (!m->gx_t || !m->gx_h || !m->gx_len) { fprintf(stderr, "OOM\n"); exit(1); }
        int64_t most[3] = {0, 0, 0};
        const int from = c->first_dense > m->layer_begin ? c->first_dense : m->layer_begin;
        for (int i = from; i < m->layer_end; i++)
            for (int k = 0; k < 3; k++) {
                char name[512];
                snprintf(name, sizeof(name), "%slayers.%d.mlp.experts.0.%s", m->prefix, i, k3[k]);
                st_tensor *t = st_find(&m->S, name);
                const int type = t ? st_ggml_type_any(t->dtype) : -1;
                const int64_t rows = k == 2 ? hidden : inter, cols = k == 2 ? inter : hidden;
                const int64_t rb = type >= 0 ? gq_row_bytes(type, cols) : -1;
                if (!t || rb < 0 || t->nbytes != rb * rows) {
                    fprintf(stderr, "%s: not %lld rows of %lld in a ggml type\n", name, (long long)rows, (long long)cols); exit(1);
                }
                m->gx_t[3 * i + k] = type; m->gx_len[3 * i + k] = t->nbytes;
                m->gx_h[3 * i + k] = coli_ggml_held_type(type, rows, cols, "G53_ILV16");
                const int64_t held = gq_row_bytes(m->gx_h[3 * i + k], cols) * rows;
                if (held > most[k]) most[k] = held;
            }
        int ilv = 0;
        for (int i = from; i < m->layer_end; i++) ilv += g53_gx_ilv(m, i);
        if (ilv) fprintf(stderr, "glm53: GGUF experts interleaved by 16 rows on %d of %d layers (G53_ILV16=0: the file's rows)\n",
                         ilv, m->layer_end - from);
        const int64_t length[GLM53_EXPERT_PIECES] = { most[0], 0, most[1], 0, most[2], 0 };
        int64_t at = 0;
        for (int p = 0; p < GLM53_EXPERT_PIECES; p++) { m->e_len[p] = length[p]; m->e_at[p] = at; at += length[p]; }
        m->e_slot = at;
        return;
    }
    const int64_t packed = inter * hidden / 2;
    const int64_t scales = inter * hidden / 64 * (int64_t)sizeof(float);
    const int64_t length[GLM53_EXPERT_PIECES] = { packed, scales, packed, scales, packed, scales };
    int64_t at = 0;
    for (int p = 0; p < GLM53_EXPERT_PIECES; p++) {
        m->e_len[p] = length[p];
        m->e_at[p] = at;
        at += length[p];
    }
    m->e_slot = at;
}

/* Indirizzi su disco di ogni esperto. Le lunghezze dichiarate dal file devono
 * combaciare con la geometria: un checkpoint che dice altro non e' questo
 * modello, e leggerlo lo stesso vorrebbe dire calcolare su byte a caso. */
static void expert_table_init(GModel *m) {
    const Cfg *c = &m->c;
    static const char *piece[GLM53_EXPERT_PIECES] = {
        "gate_proj.weight", "gate_proj.weight.qs",
        "up_proj.weight",   "up_proj.weight.qs",
        "down_proj.weight", "down_proj.weight.qs",
    };
    m->eref = calloc((size_t)c->n_layers * c->n_experts, sizeof(*m->eref));
    if (!m->eref) { fprintf(stderr, "OOM allocating expert table\n"); exit(1); }
    if (m->gx) {   /* a GGUF: three pieces, each its slice of the fused tensor */
        static const char *k3[3] = {"gate_proj.weight", "up_proj.weight", "down_proj.weight"};
        const int from = c->first_dense > m->layer_begin ? c->first_dense : m->layer_begin;
        for (int i = from; i < m->layer_end; i++)
            for (int e = 0; e < c->n_experts; e++) {
                ERef *ref = &m->eref[(size_t)i * c->n_experts + e];
                for (int k = 0; k < 3; k++) {
                    char name[512];
                    snprintf(name, sizeof(name), "%slayers.%d.mlp.experts.%d.%s", m->prefix, i, e, k3[k]);
                    st_tensor *t = st_find(&m->S, name);
                    if (!t || t->nbytes != m->gx_len[3 * i + k]) { fprintf(stderr, "missing or resized %s\n", name); exit(1); }
                    ref->fd[2 * k] = ref->fd[2 * k + 1] = t->fd;
                    ref->off[2 * k] = ref->off[2 * k + 1] = t->off;
                    if (e == 0) st_no_readahead(&m->S, t->fd);   /* three slices an expert: no readahead */
                }
                ref->contig = 0;
            }
        return;
    }

    const int from = c->first_dense > m->layer_begin ? c->first_dense : m->layer_begin;
    for (int i = from; i < m->layer_end; i++) {
        for (int e = 0; e < c->n_experts; e++) {
            ERef *ref = &m->eref[(size_t)i * c->n_experts + e];
            for (int p = 0; p < GLM53_EXPERT_PIECES; p++) {
                char name[512];
                snprintf(name, sizeof(name), "%slayers.%d.mlp.experts.%d.%s",
                         m->prefix, i, e, piece[p]);
                st_tensor *t = st_find(&m->S, name);
                if (!t) { fprintf(stderr, "missing %s\n", name); exit(1); }
                if (t->nbytes != m->e_len[p]) {
                    fprintf(stderr, "%s: %lld bytes, expected %lld\n", name,
                            (long long)t->nbytes, (long long)m->e_len[p]);
                    exit(1);
                }
                ref->fd[p] = t->fd;
                ref->off[p] = t->off;
            }
            /* Sei letture per esperto costano sei code invece di una. Vale la
             * pena accorgersi quando il file le ha gia' messe in fila. */
            ref->contig = 1;
            for (int p = 1; p < GLM53_EXPERT_PIECES; p++)
                if (ref->fd[p] != ref->fd[0] ||
                    ref->off[p] != ref->off[p - 1] + m->e_len[p - 1]) { ref->contig = 0; break; }
        }
    }
}

/* Quanti slot per layer: il budget diviso i layer sparsi. Il pavimento e' 1 e
 * non topk, perche' un pavimento a topk impegnerebbe topk*layer slot comunque,
 * cioe' molti GB, a dispetto del budget chiesto. */
static void expert_cache_init(GModel *m) {
    const Cfg *c = &m->c;
    const char *setting = getenv("GLM53_EXPERT_GB");
    /* Il default si misura: quello che resta libero dopo i pesi residenti,
     * meno un margine per lo stato della conversazione, i temporanei del
     * prefill e il resto del sistema. Un numero fisso sbaglia in entrambi i
     * versi -- su una macchina piccola va in OOM, su una grande lascia RAM
     * inutilizzata mentre il disco fa tutto il lavoro, che e' esattamente
     * quello che e' successo alla prima esecuzione vera. */
    const int from = c->first_dense > m->layer_begin ? c->first_dense : m->layer_begin;
    int sparse = m->layer_end - from;
    if (sparse < 0) sparse = 0;
    double budget;
    if (setting) budget = atof(setting);
    else {
        /* MemAvailable counts reclaimable page cache as free. Sizing this LRU
         * from it means allocating, as anonymous memory, the very pages the
         * next slot miss would have been served from: both caches hold the
         * same bytes, the model is paid for twice, and the cheap copy is the
         * one that loses. So leave the model room to stay in page cache and
         * take only what is left over. */
        double total = 0.0, free_now = 0.0;
        compat_meminfo_gb(&total, &free_now);      /* one pass, both fields */
        /* the routed experts dominate; the rest of the weights are ~7% */
        const double model_gb = (double)sparse * c->n_experts * (double)m->e_slot / 1e9 * 1.07;
        double margin = total * 0.08;
        if (margin < 4.0) margin = 4.0;
        if (total <= 0.0 || model_gb >= total - margin) {
            /* The model does not fit in RAM anyway, so page cache cannot help:
             * keep as many slots as possible, exactly as before. `total <= 0`
             * is "could not measure" and takes the same safe path. */
            budget = free_now - 3.0;
        } else {
            budget = total - model_gb - margin;
            if (budget > free_now - 3.0) budget = free_now - 3.0;
        }
        if (budget < 1.0) budget = 1.0;
        if (getenv("GLM53_VERBOSE"))
            fprintf(stderr, "expert budget: %.1f GB (%.1f total, %.1f model, "
                            "%.1f margin, %.1f available)\n",
                    budget, total, model_gb, margin, free_now);
    }
    int cap = (int)((budget * 1e9) / ((double)m->e_slot * (sparse > 0 ? sparse : 1)));
    if (g_cap_override > 0) cap = g_cap_override;      /* scelta esplicita: vince */
    if (cap < 1) cap = 1;
    if (cap > c->n_experts) cap = c->n_experts;

    m->ecache = calloc((size_t)c->n_layers, sizeof(*m->ecache));
    if (!m->ecache) { fprintf(stderr, "OOM allocating expert cache\n"); exit(1); }
    for (int i = from; i < m->layer_end; i++) {
        LCache *cache = &m->ecache[i];
        cache->cap = cap;
        cache->s = calloc((size_t)cap, sizeof(*cache->s));
        if (!cache->s) { fprintf(stderr, "OOM allocating slots for layer %d\n", i); exit(1); }
        for (int j = 0; j < cap; j++) cache->s[j].eid = -1;
    }
    if (getenv("GLM53_VERBOSE"))
        fprintf(stderr, "experts: %.1f MB slots, %d per layer across %d sparse layers "
                        "(%.1f GB resident)\n",
                m->e_slot / 1e6, cap, sparse, (double)cap * sparse * m->e_slot / 1e9);
}

static Slot *slot_find(GModel *m, int layer, int eid) {
    LCache *cache = &m->ecache[layer];
    for (int j = 0; j < cache->n; j++)
        if (cache->s[j].eid == eid) {
            cache->s[j].used = ++m->clock;
            m->hits++;
            return &cache->s[j];
        }
    return NULL;
}


/* ---------- multi-SSD mirror for streamed experts ----------
 *
 * GLM-5.3 has its own expert loader and therefore cannot inherit the mirror
 * routing used by the other engines.  st.h already owns replica validation
 * and per-shard replica fds; glm53 only needs to choose a replica
 * deterministically and use that fd for the actual expert read.
 *
 * Determinism matters: every load of (layer,eid) chooses the same drive,
 * avoiding duplicate page-cache population and making the distribution
 * reproducible.  Missing shards in a partial mirror fall back to primary.
 */
#define GLM53_MIR_REPS (1 + ST_MAX_MIR)

static int glm53_mirror_active = 0;
static int glm53_mirror_nrep = 1;
static int glm53_mirror_cut[GLM53_MIR_REPS] = {256};

static int glm53_expert_replica(int layer, int eid) {
    if (!glm53_mirror_active) return 0;

    uint32_t h = (uint32_t)layer * 2654435761u ^
                 (uint32_t)eid   * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x45d9f3bu;
    h ^= h >> 16;

    int hv = (int)(h & 255);
    int r = 0;
    while (r + 1 < glm53_mirror_nrep && hv >= glm53_mirror_cut[r])
        r++;
    return r;
}



/* Measure one drive with the same kind of large parallel reads used by
 * streamed experts.  Prefer the direct/non-cached fd when available so the
 * result reflects storage bandwidth instead of an already-warm page cache.
 *
 * The value is only a relative routing weight; absolute MB/s is not exposed
 * as a performance promise.  A failed probe returns 1 so routing always has
 * a usable positive weight. */
static int glm53_mirror_probe_weight(GModel *m, int rep) {
    enum { NREAD = 8 };
    const size_t block = 19u * 1024u * 1024u;
    const int64_t align = 4096;

    int best_i = -1;
    int64_t best_size = 0;

    for (int i = 0; i < m->S.nfd; i++) {
        int fd = st_fd_rep(&m->S, m->S.fds[i], rep);
        if (fd < 0) continue;
        if (m->S.sizes[i] < (int64_t)block * 2) continue;
        if (m->S.sizes[i] > best_size) {
            best_size = m->S.sizes[i];
            best_i = i;
        }
    }

    if (best_i < 0) return 1;

    int primary_fd = m->S.fds[best_i];
    int fd = st_direct_fd_rep(&m->S, primary_fd, rep);
    if (fd < 0) fd = st_fd_rep(&m->S, primary_fd, rep);
    if (fd < 0) return 1;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int64_t bytes = 0;

#ifdef _OPENMP
#pragma omp parallel for reduction(+:bytes)
#endif
    for (int j = 0; j < NREAD; j++) {
        void *buf = NULL;
        if (posix_memalign(&buf, (size_t)align, block) != 0 || !buf)
            continue;

        int64_t usable = best_size - (int64_t)block - align;
        int64_t off = ((int64_t)(j + 1) * usable) / (NREAD + 1);
        off &= ~(align - 1);

        ssize_t got;
        do {
            got = pread(fd, buf, block, off);
        } while (got < 0 && errno == EINTR);

        if (got > 0) bytes += got;
        compat_aligned_free(buf);   /* _aligned_malloc on Windows */
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);

    double sec =
        (double)(t1.tv_sec - t0.tv_sec) +
        (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;

    if (sec <= 0.0 || bytes <= 0) return 1;

    double mib_s = ((double)bytes / (1024.0 * 1024.0)) / sec;
    int weight = (int)(mib_s + 0.5);

    if (weight < 1) weight = 1;
    if (weight > 1000000) weight = 1000000;

    fprintf(stderr,
            "[GLM53 MIRROR] probe drive %d: %.0f MiB/s\n",
            rep, mib_s);

    return weight;
}

static void glm53_mirror_setup(GModel *m, const char *primary_dir) {
    const char *env = getenv("COLI_MODEL_MIRROR");
    if (!env || !*env) env = getenv("SNAP_MIRROR");
    if (!env || !*env) return;

    st_mirror_reset(&m->S);

    char dirs[4096];
    snprintf(dirs, sizeof(dirs), "%s", env);

    int nrep = 1;
    char *p = dirs;

    while (p && *p) {
        char *sep = p;
        while (*sep && *sep != ';' && *sep != ',') sep++;

        int last = (*sep == 0);
        *sep = 0;

        while (*p == ' ') p++;
        size_t n = strlen(p);
        while (n && p[n - 1] == ' ') p[--n] = 0;

        if (*p) {
            if (!strcmp(p, primary_dir)) {
                fprintf(stderr,
                        "[GLM53 MIRROR] %s equals primary model dir -- ignored\n",
                        p);
            } else if (nrep >= GLM53_MIR_REPS) {
                fprintf(stderr,
                        "[GLM53 MIRROR] too many mirrors; max %d -- %s ignored\n",
                        ST_MAX_MIR, p);
            } else {
                int nf = st_mirror_add(&m->S, p);
                if (nf > 0) {
                    fprintf(stderr,
                            "[GLM53 MIRROR] replica %d: %s (%d/%d shards)\n",
                            nrep, p, nf, m->S.nfd);
                    nrep++;
                } else {
                    fprintf(stderr,
                            "[GLM53 MIRROR] %s: no usable shards -- ignored\n",
                            p);
                }
            }
        }

        p = last ? NULL : sep + 1;
    }

    if (nrep < 2) return;

    glm53_mirror_nrep = nrep;

    /*
     * COLI_DISK_WEIGHTS is one positive integer per drive:
     * primary,mirror1[,mirror2...].
     *
     * When it is unset or invalid, measure every active drive at startup
     * using large parallel reads and derive the deterministic expert-routing
     * split from the measured relative bandwidth.
     */
    int weight[GLM53_MIR_REPS] = {0};
    int valid = 0;
    const char *wenv = getenv("COLI_DISK_WEIGHTS");

    if (wenv && *wenv) {
        char wb[512];
        snprintf(wb, sizeof(wb), "%s", wenv);

        char *q = wb;
        int nw = 0;
        valid = 1;

        while (q && *q && nw < GLM53_MIR_REPS) {
            char *end = NULL;
            long v = strtol(q, &end, 10);
            if (end == q || v <= 0 || v > 1000000) {
                valid = 0;
                break;
            }

            weight[nw++] = (int)v;

            while (*end == ' ') end++;
            if (!*end) {
                q = NULL;
            } else if (*end == ',') {
                q = end + 1;
                while (*q == ' ') q++;
            } else {
                valid = 0;
                break;
            }
        }

        if (nw != nrep) valid = 0;
    }

    if (!valid) {
        if (wenv && *wenv)
            fprintf(stderr,
                    "[GLM53 MIRROR] invalid COLI_DISK_WEIGHTS '%s' for %d drives; probing bandwidth\n",
                    wenv, nrep);

        for (int r = 0; r < nrep; r++)
            weight[r] = glm53_mirror_probe_weight(m, r);
    }

    long total = 0;
    for (int r = 0; r < nrep; r++) total += weight[r];

    long accum = 0;
    for (int r = 0; r < nrep; r++) {
        accum += weight[r];
        int cut = (int)((256L * accum + total / 2) / total);
        if (cut < 1) cut = 1;
        if (cut > 256) cut = 256;
        glm53_mirror_cut[r] = cut;
    }
    glm53_mirror_cut[nrep - 1] = 256;

    glm53_mirror_active = 1;

    fprintf(stderr, "[GLM53 MIRROR] %d drives | routing", nrep);
    int prev = 0;
    for (int r = 0; r < nrep; r++) {
        int share = glm53_mirror_cut[r] - prev;
        fprintf(stderr, "%s%d%%",
                r ? " / " : " ",
                (int)((100L * share + 128) / 256));
        prev = glm53_mirror_cut[r];
    }
    fprintf(stderr, "%s\n",
            valid ? " (COLI_DISK_WEIGHTS)" : " (startup bandwidth probe)");
}

static int glm53_expert_read_replica(GModel *m, const ERef *ref, int layer, int eid) {
    int rep = glm53_expert_replica(layer, eid);

    /* A routed expert is one logical object. A partial mirror is allowed, but
     * if even one of its six pieces is absent on the selected replica, route
     * the WHOLE expert to the primary. Never mix pieces of one expert across
     * drives. */
    if (rep > 0) {
        for (int p = 0; p < GLM53_EXPERT_PIECES; p++) {
            if (st_fd_rep(&m->S, ref->fd[p], rep) < 0)
                return 0;
        }
    }
    return rep;
}

static void expert_read(GModel *m, int layer, int eid, Slot *slot) {
    const ERef *ref = &m->eref[(size_t)layer * m->c.n_experts + eid];
    int metal_slot = 0;
#ifdef COLI_METAL
    metal_slot = g_metal_ready;
#endif

    int rep = glm53_expert_read_replica(m, ref, layer, eid);
    const int ilv = g53_gx_ilv(m, layer);   /* interleaved at the read: the slot's own bytes */

    /* The batched Metal MoE uses resolve() on expert pointers.
     * st_map_shard_range() may return a pointer inside an mmap rather than its
     * 16-KiB-aligned base, so those views cannot be registered safely.
     * Metal-active slots therefore own one stable aligned slab; CPU-only runs
     * retain the zero-copy mmap fast path, using the selected replica. */
    if (!metal_slot && !ilv) {
        int mapped_ok = 1;
        for (int p = 0; p < GLM53_EXPERT_PIECES && mapped_ok; p++) {
            if (!e_len_at(m, layer, p)) { slot->piece[p] = NULL; continue; }   /* a GGUF's empty scale piece */
            int fd = rep > 0 ? st_fd_rep(&m->S, ref->fd[p], rep) : ref->fd[p];
            const void *pr = st_map_shard_range(fd, ref->off[p], e_len_at(m, layer, p));
            if (!pr) {
                mapped_ok = 0;
                break;
            }
            slot->piece[p] = (uint8_t *)pr;
        }
        if (mapped_ok) {
            slot->eid = eid;
            return;
        }
    }

    /* Fallback/Metal path: write into memory owned by the slot. Metal requires
     * page alignment and a page-multiple registration length. The base stays
     * stable across LRU reuse, so registration happens only on first allocation.
     * The direct reads (g53_direct) put each piece on a window of its own that
     * starts at an aligned address, ST_DIRECT_ALIGN slack before it and after. */
    const int direct = !metal_slot && g53_direct();
    if (!slot->own) {
        size_t need = ((size_t)m->e_slot + 16383u) & ~(size_t)16383u;
        void *p = NULL;
        if (metal_slot) {
            if (posix_memalign(&p, 16384, need) != 0) p = NULL;
            slot->own_al = 1;
        } else if (direct) {
            need = (size_t)m->e_slot + 2u * GLM53_EXPERT_PIECES * ST_DIRECT_ALIGN;
            if (posix_memalign(&p, ST_DIRECT_ALIGN, need) != 0) p = NULL;
            slot->own_al = 1;
        } else {
            p = malloc((size_t)m->e_slot);
            need = (size_t)m->e_slot;
        }
        slot->own = (uint8_t *)p;
        slot->own_len = need;
        if (!slot->own) {
            fprintf(stderr, "OOM allocating expert slot (%.1f MB): the expert cache does not fit "
                            "in memory; reduce it with --ram N or GLM53_EXPERT_GB=N (#1375)\n",
                    m->e_slot / 1e6);
            exit(1);
        }
#ifdef COLI_METAL
        if (metal_slot) {
            coli_metal_register(slot->own, slot->own_len);
            slot->metal_registered = 1;
        }
#endif
#ifdef COLI_CUDA
        if (xt_cuda() && g53_slot_pin_on() && coli_cuda_host_register(slot->own, slot->own_len)) slot->cu_pinned = 1;
#endif
    }

    if (!direct)
        for (int p = 0; p < GLM53_EXPERT_PIECES; p++)
            slot->piece[p] = slot->own + m->e_at[p];
    else if (ref->contig) {   /* one window: the six pieces after the first one's offset in its block */
        const int64_t pad = ref->off[0] % ST_DIRECT_ALIGN;
        for (int p = 0; p < GLM53_EXPERT_PIECES; p++) slot->piece[p] = slot->own + pad + m->e_at[p];
    } else {   /* a window a piece, each at an aligned address plus its offset's remainder */
        int64_t at = 0;
        for (int p = 0; p < GLM53_EXPERT_PIECES; p++) {
            const int64_t w = (at + ST_DIRECT_ALIGN - 1) & ~(int64_t)(ST_DIRECT_ALIGN - 1);
            const int64_t pad = e_len_at(m, layer, p) ? ref->off[p] % ST_DIRECT_ALIGN : 0;
            slot->piece[p] = slot->own + w + pad;
            at = w + pad + m->e_len[p];   /* the slot's room for the piece, the file's or the interleaved form */
        }
    }

    if (ref->contig) {
        if (direct)
            st_read_range_rep(&m->S, ref->fd[0], rep, ref->off[0], m->e_slot, slot->piece[0], m->e_slot, 0, 1, "expert");
        else {
            int fd = rep > 0 ? st_fd_rep(&m->S, ref->fd[0], rep) : ref->fd[0];
            st_pread_full(fd, slot->own, m->e_slot, ref->off[0], "expert");
        }
    } else {
        for (int p = 0; p < GLM53_EXPERT_PIECES; p++) {
            if (!e_len_at(m, layer, p)) continue;
            int fd = rep > 0 ? st_fd_rep(&m->S, ref->fd[p], rep) : ref->fd[p];
            const int k = p / 2;
            if (m->gx && m->gx_h[3 * layer + k] != m->gx_t[3 * layer + k]) {   /* through a copy, interleaved */
                static __thread uint8_t *raw; static __thread int64_t raw_n;
                const int64_t n = e_len_at(m, layer, p), pad = direct ? ref->off[p] % ST_DIRECT_ALIGN : 0;
                if (raw_n < n + 2 * ST_DIRECT_ALIGN) {   /* aligned, with the direct read's slack */
                    compat_aligned_free(raw); raw = NULL; raw_n = 0;
                    if (posix_memalign((void **)&raw, ST_DIRECT_ALIGN, (size_t)(n + 2 * ST_DIRECT_ALIGN)) != 0 || !raw) {
                        fprintf(stderr, "OOM reading a GGUF expert\n"); exit(1); }
                    raw_n = n + 2 * ST_DIRECT_ALIGN;
                }
                if (direct) st_read_range_rep(&m->S, ref->fd[p], rep, ref->off[p], n, raw + pad, n, 0, 1, "expert piece");
                else st_pread_full(fd, raw, n, ref->off[p], "expert piece");
                const int rows = k == 2 ? m->c.hidden : m->c.moe_inter, cols = k == 2 ? m->c.moe_inter : m->c.hidden;
                gq_r16_pack(m->gx_h[3 * layer + k], slot->piece[p], raw + pad, rows, cols);
                continue;
            }

            if (direct)
                st_read_range_rep(&m->S, ref->fd[p], rep, ref->off[p], e_len_at(m, layer, p), slot->piece[p],
                                  e_len_at(m, layer, p), 0, 1, "expert piece");
            else
                st_pread_full(fd,
                              slot->own + m->e_at[p],
                              e_len_at(m, layer, p),
                              ref->off[p],
                              "expert piece");
        }
    }

    slot->eid = eid;

    /* expert_read runs inside a parallel load loop, so these counters are
     * shared. */
#ifdef _OPENMP
#pragma omp atomic
#endif
    m->miss++;

#ifdef _OPENMP
#pragma omp atomic
#endif
    m->ebytes += (uint64_t)m->e_slot;
}

/* Lo slot dell'esperto chiesto, letto se non c'e'. La vittima e' quella usata
 * meno di recente. */
static double now_s(void);
/* G53_PHASES=1: a decode token's time by part, printed a turn (the [glm53] phases: line): the chain's frame
 * before the routed experts (attention, mixes, router), the routing, the look-ahead, the tier's issue, the
 * CPU's experts (their reads included), the wait for the device's, the weighted sum, the rest of the layer
 * (the shared expert's frame, the branch sum). Decode rows only (one row). */
enum { G53P_FRAME, G53P_ROUTE, G53P_LA, G53P_ISSUE, G53P_CPU, G53P_JOIN, G53P_SUM, G53P_TAIL, G53P_HEAD, G53P_EDGE, G53P_PICK, G53P_N };
static double g53p_t[G53P_N];
static int g53p_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("G53_PHASES"); on = e && *e == '1'; }
    return on;
}
#define G53P_MARK(k, t) do { if (g53p_on()) { const double n_ = now_s(); g53p_t[k] += n_ - (t); (t) = n_; } } while (0)
static void ehit_mark(GModel *m, int layer, int eid);
static void hits_emit(GModel *m);
static void emap_emit(GModel *m);
/* The slot a full layer cache gives up: the least recently used of those the Vulkan tier does not hold (Slot.pin,
 * #3429), and before it, with tier_first, the least recently used whose expert the tier keeps (vkt_ram_first). Every
 * slot held (the tier's hooks leave the CPU its top-k, so only a cache of fewer slots): the least recently used. */
static int g53_victim(GModel *m, LCache *cache, int index, int tier_first) {
    (void)m;
    int lru = -1, dev = -1, any = 0;
    for (int j = 0; j < cache->n; j++) {
        if (cache->s[j].used < cache->s[any].used) any = j;
        if (cache->s[j].pin) continue;
        if (lru < 0 || cache->s[j].used < cache->s[lru].used) lru = j;
        if (tier_first && cache->s[j].eid >= 0 && XT(ram_first)(index, cache->s[j].eid) &&
            (dev < 0 || cache->s[j].used < cache->s[dev].used)) dev = j;
    }
    if (dev >= 0) { XT(ram_gave)(); return dev; }
    return lru >= 0 ? lru : any;
}
static Slot *expert_slot(GModel *m, int layer, int eid) {
    ehit_mark(m, layer, eid);
    Slot *slot = slot_find(m, layer, eid);
    if (slot) return slot;
    LCache *cache = &m->ecache[layer];
    if (cache->n < cache->cap) slot = &cache->s[cache->n++];
    else slot = &cache->s[g53_victim(m, cache, layer, 0)];
    double t_read0 = now_s();
    expert_read(m, layer, eid, slot);
    m->t_disk += now_s() - t_read0;
    slot->used = ++m->clock;
    return slot;
}

/* Le tre matrici di un esperto, che puntano dentro al suo slot. */
static void expert_mats(const GModel *m, int layer, const Slot *slot, Mat *gate, Mat *up, Mat *down) {
    const int hidden = m->c.hidden, inter = m->c.moe_inter;
    if (m->gx) {   /* a GGUF expert: three ggml matrices of the layer's types, as held */
        const int *t = m->gx_h + 3 * layer;
        memset(gate, 0, sizeof *gate); memset(up, 0, sizeof *up); memset(down, 0, sizeof *down);
        gate->fmt = up->fmt = down->fmt = G53_GGML;
        gate->q4 = slot->piece[0]; gate->gs = t[0]; gate->rows = inter; gate->columns = hidden;
        up->q4 = slot->piece[2]; up->gs = t[1]; up->rows = inter; up->columns = hidden;
        down->q4 = slot->piece[4]; down->gs = t[2]; down->rows = hidden; down->columns = inter;
        return;
    }
    const Mat shape[3] = {
        { 4, NULL, NULL, slot->piece[0], (const float *)slot->piece[1],
          inter, hidden, 64, NULL, 0, NULL, NULL, 0, 0, 0, NULL, 0 },
        { 4, NULL, NULL, slot->piece[2], (const float *)slot->piece[3],
          inter, hidden, 64, NULL, 0, NULL, NULL, 0, 0, 0, NULL, 0 },
        { 4, NULL, NULL, slot->piece[4], (const float *)slot->piece[5],
          hidden, inter, 64, NULL, 0, NULL, NULL, 0, 0, 0, NULL, 0 },
    };
    *gate = shape[0]; *up = shape[1]; *down = shape[2];
}

/* expert_block_reserve picks a slot for each of ids[0..here) (hits, then the
 * least recently used victims, a slot the Vulkan tier already holds first) and
 * lists in to_read the ones still to be read; expert_block_read also reads them.
 *
  * Un blocco di `here` esperti distinti del layer (here <= gli slot della cache):
 * ognuno riceve uno slot, quello dove sta gia' se c'e', altrimenti il meno usato di
 * recente, prenotato subito; poi i mancanti si leggono in parallelo. slot_of[i] e'
 * lo slot di ids[i]; to_read e' spazio di lavoro da `here` interi. */
static int expert_block_reserve(GModel *m, int index, const int *ids, int here,
                                int *slot_of, int *to_read) {
    LCache *cache = &m->ecache[index];
    int reads = 0;
    for (int i = 0; i < here; i++) {
        const int eid = ids[i];
        ehit_mark(m, index, eid);
        Slot *hit = slot_find(m, index, eid);
        if (hit) { slot_of[i] = (int)(hit - cache->s); continue; }
        Slot *victim;
        if (cache->n < cache->cap) victim = &cache->s[cache->n++];
        else victim = &cache->s[g53_victim(m, cache, index, 1)];   /* il meno usato; prima uno che il tier tiene gia' */
        /* prenotato subito: cosi' la scelta successiva non lo ripesca */
        victim->used = ++m->clock;
        victim->eid = -1;
        slot_of[i] = (int)(victim - cache->s);
        to_read[reads++] = i;
    }
    return reads;
}

static void expert_block_read(GModel *m, int index, const int *ids, int here,
                              int *slot_of, int *to_read) {
    LCache *cache = &m->ecache[index];
    const int reads = expert_block_reserve(m, index, ids, here, slot_of, to_read);
    double t_batch0;
    t_batch0 = now_s();
    /* the team only for reads to share: a block wholly in the cache (the tier's in-place reads, COLI_VK_TIER_ATS) forked it
     * for nothing, about 0.5 ms a decode step on a GB10 */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (reads > 1)
#endif
    for (int r = 0; r < reads; r++) {
        const int i = to_read[r];
        expert_read(m, index, ids[i], &cache->s[slot_of[i]]);
    }
    m->t_disk += now_s() - t_batch0;  /* fuori dalla regione omp: e' il muro del batch */
}

#if defined(COLI_VULKAN) || defined(COLI_CUDA)
/* ---- G53_LOOKAHEAD: the next MoE layer's experts read while this one computes ----------
 * A decode step on the expert tier reads the experts neither the tier nor the RAM cache holds
 * when their layer comes (ffn_vk_cpu: expert_block_read, then the compute): the disk waits for
 * the layer and the layer for the disk. Once a layer has routed, the next MoE layer's router
 * runs on this layer's input (the input changes little from one layer to the next), and the
 * interest ledger (expert_ledger.h: each prediction scored when its layer routes, by source and
 * rank) picks the likeliest the next layer's tier and cache lack, up to 8, none under
 * G53_LEDGER_FLOOR (0.3). A thread reads them into that layer's cache while this layer computes
 * and stops when the layer arrives (g53la_wait), the read in flight finished. The prediction only
 * chooses what to read: the layer routes on its own input, and a wrong read is a cache entry.
 * G53_LOOKAHEAD=0: off. */
static ExpertLedger g_g53_el;
static int g_g53_el_tried;
static struct {
    pthread_mutex_t mx; pthread_cond_t cv, done;
    int started, have, busy, stop, layer, n, ids[8], wlayer, rlayer, rn, rids[8];
    GModel *m;
} g_g53la = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER,
             0, 0, 0, 0, -1, 0, {0}, -1, -1, 0, {0}, NULL};
static unsigned long long g_g53la_reads, g_g53la_used, g_g53la_steps;
static int g53la_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("G53_LOOKAHEAD"); on = !(e && *e == '0'); }
    return on;
}
static ExpertLedger *g53_ledger(const GModel *m) {
    if (!g_g53_el_tried) {
        g_g53_el_tried = 1;
        const char *f = getenv("G53_LEDGER_FLOOR");
        const float floor = f && *f ? (float)atof(f) : 0.85f;   /* t101/t105: lower floors read more and lost */
        if (el_init(&g_g53_el, m->c.n_layers, m->c.topk, 1024, floor))
            fprintf(stderr, "[glm53] look-ahead: the next MoE layer's likeliest experts read while this one computes "
                            "(router ranks and the token before's, by measured precision; none under %.2f; G53_LOOKAHEAD=0 off)\n", floor);
    }
    return g_g53_el.on ? &g_g53_el : NULL;
}
/* eid into layer's RAM cache when it is not there: the least recently used slot (expert_block_reserve's
 * choice without the tier's preference, which this thread does not ask). 1 when it read. */
static int g53la_read_one(GModel *m, int layer, int eid) {
    LCache *cache = &m->ecache[layer];
    for (int j = 0; j < cache->n; j++) if (cache->s[j].eid == eid) return 0;
    Slot *victim;
    if (cache->n < cache->cap) victim = &cache->s[cache->n++];
    else {
        const int v = g53_victim(m, cache, layer, 0);
        if (cache->s[v].pin) return 0;   /* every slot the tier's: no read ahead */
        victim = &cache->s[v];
    }
    victim->used = ++m->clock;
    victim->eid = -1;
    expert_read(m, layer, eid, victim);
    return 1;
}
static void *g53la_main(void *arg) {
    (void)arg;
    coli_team_unpin_self();   /* not its starter's pinned core */
    pthread_mutex_lock(&g_g53la.mx);
    for (;;) {
        while (!g_g53la.have) pthread_cond_wait(&g_g53la.cv, &g_g53la.mx);
        g_g53la.have = 0;
        const int layer = g_g53la.layer, n = g_g53la.n;
        int ids[8];
        memcpy(ids, g_g53la.ids, (size_t)n * sizeof(int));
        GModel *m = g_g53la.m;
        g_g53la.rlayer = layer; g_g53la.rn = 0;
        for (int k = 0; k < n && !g_g53la.stop && !g_g53la.have; k++) {
            g_g53la.wlayer = layer;
            pthread_mutex_unlock(&g_g53la.mx);
            const int got = g53la_read_one(m, layer, ids[k]);
            pthread_mutex_lock(&g_g53la.mx);
            g_g53la.wlayer = -1;
            if (got) { g_g53la.rids[g_g53la.rn++] = ids[k]; g_g53la_reads++; }
            pthread_cond_broadcast(&g_g53la.done);
        }
        if (!g_g53la.have) g_g53la.busy = 0;
        pthread_cond_broadcast(&g_g53la.done);
    }
    return NULL;
}
static void g53la_post(GModel *m, int layer, const int *ids, int n) {
    if (n < 1) return;
    pthread_mutex_lock(&g_g53la.mx);
    if (!g_g53la.started) {
        pthread_t th;
        if (pthread_create(&th, NULL, g53la_main, NULL) != 0) { pthread_mutex_unlock(&g_g53la.mx); return; }
        pthread_detach(th);
        g_g53la.started = 1;
    }
    g_g53la.m = m; g_g53la.layer = layer; g_g53la.n = n > 8 ? 8 : n;
    memcpy(g_g53la.ids, ids, (size_t)g_g53la.n * sizeof(int));
    g_g53la.have = 1; g_g53la.busy = 1; g_g53la.stop = 0;
    pthread_cond_signal(&g_g53la.cv);
    pthread_mutex_unlock(&g_g53la.mx);
}
/* layer about to use its cache: the reads into it stop after the one in flight; those the layer's
 * own routing (chosen[0..k)) uses are counted */
static void g53la_wait(int layer, const int *chosen, int k) {
    if (!g_g53la.started) return;
    pthread_mutex_lock(&g_g53la.mx);
    if (g_g53la.busy && g_g53la.rlayer == layer) g_g53la.stop = 1;
    while (g_g53la.wlayer == layer || (g_g53la.busy && g_g53la.rlayer == layer && !g_g53la.have))
        pthread_cond_wait(&g_g53la.done, &g_g53la.mx);
    if (g_g53la.rlayer == layer) {
        for (int r = 0; r < g_g53la.rn; r++)
            for (int j = 0; j < k; j++) if (chosen[j] == g_g53la.rids[r]) { g_g53la_used++; break; }
        g_g53la.rn = 0; g_g53la.rlayer = -1;
    }
    pthread_mutex_unlock(&g_g53la.mx);
}
typedef struct { GModel *m; int layer; } G53Have;
static int g53_have(void *ctx, int eid) {
    const G53Have *h = ctx;
    if (XT(resident)(h->layer, eid)) return 1;
    const LCache *cache = &h->m->ecache[h->layer];
    for (int j = 0; j < cache->n; j++) if (cache->s[j].eid == eid) return 1;
    return 0;
}
/* a decode row's routing of layer index done (chosen): the ledger scores it, and the next MoE
 * layer's router on the same input picks what to read ahead */
static void g53la_step(GModel *m, int index, const float *x, const int *chosen) {
    const Cfg *c = &m->c;
    ExpertLedger *el = g53_ledger(m);
    if (!el) return;
    el_resolve(el, index, chosen, c->topk);
    const int nl = index + 1;
    if (nl >= m->layer_end || nl < c->first_dense || !m->layer[nl].router) return;
    const GLayer *ln = &m->layer[nl];
    const int E = c->n_experts, D = c->hidden, K = c->topk;
    float *choice = malloc((size_t)E * sizeof(float));
    if (!choice) return;
    if (g_g53_next_scores) memcpy(choice, g_g53_next_scores, (size_t)E * sizeof(float));
    else g53_router_dots(ln->router, E, D, x, 1, choice);
    for (int e = 0; e < E; e++) choice[e] = sigmoidf_(choice[e]) + (ln->rbias ? ln->rbias[e] : 0.0f);
    int pred[EL_RANKS];
    const int np = K < EL_RANKS ? K : EL_RANKS;
    for (int k = 0; k < np; k++) {
        int best = 0;
        for (int e = 1; e < E; e++) if (choice[e] > choice[best]) best = e;
        pred[k] = best; choice[best] = -INFINITY;
    }
    free(choice);
    G53Have have = {m, nl};
    int ids[8];
    static int most = -1;   /* G53_LOOKAHEAD_MAX: reads a layer at most (the RAM cache is small beside the host pool) */
    if (most < 0) { const char *e = getenv("G53_LOOKAHEAD_MAX"); most = e && atoi(e) > 0 ? atoi(e) : 2; if (most > 8) most = 8; }
    const int n = el_plan(el, nl, pred, np, g53_have, &have, ids, most);
    g_g53la_steps++;
    g53la_post(m, nl, ids, n);
}
#endif

#if defined(COLI_VULKAN) || defined(COLI_CUDA)
/* ---- the routed experts on the Vulkan device (COLI_VULKAN=1) -----------------------
 * The shared tier (vk_tier.c) keeps a cache of routed experts on the device: warm from
 * .coli_usage, then adapting (an expert the CPU computes is offered to it, promoted when
 * there is room or when it is hotter than the coldest resident, which is evicted).
 * ffn_layer_vk takes a layer's routed experts by blocks of GLM53_VK_ROWS rows: the
 * resident (row, rank) pairs go to the device as one batch (XT(issue)) while the CPU
 * reads and computes the others into rows of their own (ffn_vk_cpu: the cache-sized
 * blocks of ffn_layer), then every rank of every row joins `out` in routing order,
 * after the shared expert that ffn_layer wrote first. The device clamps exactly as
 * swiglu_clamped does only for swiglu_limit > 0 (the CPU clamps at 0 too, the shader
 * does not), so the tier runs only then. Without COLI_VULKAN nothing here runs. */
#define GLM53_VK_ROWS 64
/* An expert's bytes as the tier reads them: a GGUF's blocks as the file has them (no scale
 * pieces), the ones a slot holds interleaved back to rows in slot->vk_rows, kept until
 * glm53_drop_rows (the tier's release, or right after a note). */
static VktExpertSrc glm53_slot_src(const GModel *m, int layer, Slot *slot) {
    if (m->gx) {
        if (!g53_gx_ilv(m, layer)) return (VktExpertSrc){slot->piece[0], slot->piece[2], slot->piece[4], NULL, NULL, NULL};
        const int64_t D = m->c.hidden, I = m->c.moe_inter;
        const int64_t b[3] = { m->gx_len[3 * layer], m->gx_len[3 * layer + 1], m->gx_len[3 * layer + 2] };
        if (!slot->vk_rows && !(slot->vk_rows = malloc((size_t)(b[0] + b[1] + b[2])))) {
            fprintf(stderr, "OOM GGUF expert for the Vulkan tier\n"); exit(1);
        }
        uint8_t *dst[3] = { slot->vk_rows, slot->vk_rows + b[0], slot->vk_rows + b[0] + b[1] };
        for (int k = 0; k < 3; k++) {
            const int h = m->gx_h[3 * layer + k];
            if (h != m->gx_t[3 * layer + k]) gq_r16_unpack(h, dst[k], slot->piece[2 * k], (int)(k == 2 ? D : I), (int)(k == 2 ? I : D));
            else memcpy(dst[k], slot->piece[2 * k], (size_t)b[k]);
        }
        return (VktExpertSrc){dst[0], dst[1], dst[2], NULL, NULL, NULL};
    }
    return (VktExpertSrc){slot->piece[0], slot->piece[2], slot->piece[4],
                          slot->piece[1], slot->piece[3], slot->piece[5]};
}
static void glm53_drop_rows(Slot *slot) { free(slot->vk_rows); slot->vk_rows = NULL; }
/* The tier's streaming (a big prompt chunk's cold experts on the device): a group of
 * experts read as ffn_vk_cpu reads them (expert_block_read: the layer cache, the misses
 * in parallel), up to the cache's capacity, each valid until the next read. */
static int glm53_vk_load_batch(void *ctx, int index, const int *e, int n, VktExpertSrc *srcs, void **h) {
    GModel *m = ctx;
    LCache *cache = &m->ecache[index];
    /* held until the tier's release (vk_tier.h), not only until the next read: the device reads a decode step's held
     * experts in place (COLI_VK_TIER_ATS) while the CPU's misses are read into the same cache (#3429). The CPU keeps
     * room for a row's top-k besides */
    const int most = g53_room(cache) - m->c.topk;
    if (n > most) n = most;
    if (n < 1 || n > 64) return 0;
    int slot_of[64], to_read[64];
    expert_block_read(m, index, e, n, slot_of, to_read);
    for (int u = 0; u < n; u++) {
        Slot *slot = &cache->s[slot_of[u]];
        slot->used = ++m->clock;
        slot->pin++;
        srcs[u] = glm53_slot_src(m, index, slot); h[u] = slot;
    }
    return n;
}
static int glm53_vk_load(void *ctx, int index, int e, VktExpertSrc *src, void **h) {
    return glm53_vk_load_batch(ctx, index, &e, 1, src, h) == 1;
}
static void glm53_vk_unhold(void *ctx, void *h) {
    (void)ctx;
    Slot *slot = h;
    if (slot->pin > 0) slot->pin--;
    if (!slot->pin) glm53_drop_rows(slot);   /* another hold of the same expert still reads its rows */
}
/* G53_CPU1 (on): a decode row's CPU experts of a block at once, where each was mlp3_rows' three calls (a parallel
 * region each, split statically over cores of two speeds: some 15 a layer). x quantized once, every expert's gate
 * and up rows in one region handed out dynamically, swiglu_clamped, each activation quantized, every down row in a
 * second region: gq_row_all on the same rows and the same quantized activations as mm takes for one row
 * (gq_matmul_act's path below GQ_EXACT_ROWS), so the same bits. 0, nothing done: a block whose matrices are not
 * all plain GGUF blocks the integer kernels take. */
static int g53_cpu1_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("G53_CPU1"); on = !(e && *e == '0'); }
    return on;
}
static int g53_cpu1(GModel *m, int index, const float *x, const int *eids, int here, const int *slot_of,
                    const uint8_t *want, const int *ib, int n, float *ctb) {
    const Cfg *c = &m->c;
    const int D = c->hidden;
    if (here < 1 || here > 64) return 0;
    LCache *cache = &m->ecache[index];
    Mat G[64], U[64], Dn[64];
    for (int u = 0; u < here; u++) {
        expert_mats(m, index, &cache->s[slot_of[u]], &G[u], &U[u], &Dn[u]);
        const Mat *w[3] = {&G[u], &U[u], &Dn[u]};
        for (int k = 0; k < 3; k++)
            if (w[k]->fmt != G53_GGML || w[k]->resident || !w[k]->q4 || gq_r16_base(w[k]->gs) >= 0 || !gq_int_ok(w[k]->gs, w[k]->columns))
                return 0;
        if (G[u].rows != G[0].rows || U[u].rows != G[0].rows || G[u].columns != D || U[u].columns != D ||
            Dn[u].columns != G[0].rows || Dn[u].rows != D) return 0;
    }
    const int F = G[0].rows;
    static float *buf; static size_t cap;
    const size_t need = (size_t)here * (2 * (size_t)F + (size_t)D);
    if (need > cap) {
        float *nb = (float *)realloc(buf, need * sizeof(float));
        if (!nb) return 0;
        buf = nb; cap = need;
    }
    float *sg = buf, *su = sg + (size_t)here * F, *y = su + (size_t)here * F;
    gq_act ax; memset(&ax, 0, sizeof ax);
    if (gq_act_set(&ax, x, 1, D)) { gq_act_free(&ax); return 0; }
    const int64_t rgu0 = gq_row_bytes(G[0].gs, D);
    (void)rgu0;
    #pragma omp parallel for schedule(dynamic, 16)
    for (long r = 0; r < (long)here * 2 * F; r++) {
        const int u = (int)(r / (2 * F)), rr = (int)(r % (2 * F)), k = rr >= F, o = k ? rr - F : rr;
        const Mat *w = k ? &U[u] : &G[u];
        gq_row_all((k ? su : sg) + (size_t)u * F + o, F, &ax, w->q4 + (size_t)o * (size_t)gq_row_bytes(w->gs, D), w->gs, D);
    }
    gq_act_free(&ax);
    for (int u = 0; u < here; u++) swiglu_clamped(sg + (size_t)u * F, su + (size_t)u * F, F, c->swiglu_limit);
    gq_act ad[64];
    memset(ad, 0, sizeof ad);
    int bad = 0;
    for (int u = 0; u < here && !bad; u++) bad = gq_act_set(&ad[u], sg + (size_t)u * F, 1, F) != 0;
    if (!bad) {
        #pragma omp parallel for schedule(dynamic, 16)
        for (long r = 0; r < (long)here * D; r++) {
            const int u = (int)(r / D), o = (int)(r % D);
            gq_row_all(y + (size_t)u * D + o, D, &ad[u], Dn[u].q4 + (size_t)o * (size_t)gq_row_bytes(Dn[u].gs, F), Dn[u].gs, F);
        }
    }
    for (int u = 0; u < here; u++) gq_act_free(&ad[u]);
    if (bad) return 0;
    for (int u = 0; u < here; u++)
        for (int i = 0; i < n; i++)
            if (want[i] && ib[i] == eids[u]) memcpy(ctb + (size_t)i * D, y + (size_t)u * D, (size_t)D * sizeof(float));
    return 1;
}
/* Pairs i of one block that want[i] marks, on the CPU: their experts in first-seen
 * order, in blocks of the layer's cache slots as ffn_layer reads them, each computed
 * once for all its rows into ctb[i]. note: offer each to the tier. */
/* COLI_VK_TIER_IDLE (the CUDA tier): a prompt step's experts the CPU keeps from the start, computed while the tier's
 * issue waits for a sub-batch still on the device (vk_tier.h's cpu_plan/cpu_idle), each as ffn_vk_cpu computes it: its
 * rows gathered in pair order, one mlp3_rows, its products into ctb by pair. ffn_layer_vk then leaves them out of the
 * CPU share after the issue and gives the tier their notes there (none from inside the issue; a slot reused meanwhile
 * gives none). The same products in the same places, summed in rank order as before. */
static struct {
    int on, index, rows, K, n, next, cap, rcap;
    GModel *m; const float *x, *wb; const int *ib;
    float *ctb, *sg, *su, *tmp, *xg;
    int *eids, *slot_e, *rws; uint8_t *done;
} g_g53i;
static void g53i_plan(void *ctx, int layer, const int *eids, int n) {
    (void)ctx;
    if (!g_g53i.on || layer != g_g53i.index || n < 1 || n > g_g53i.cap) return;
    memcpy(g_g53i.eids, eids, (size_t)n * sizeof(int));
    g_g53i.n = n; g_g53i.next = 0;
}
static int g53i_idle(void *ctx) {
    (void)ctx;
    if (!g_g53i.on || g_g53i.next >= g_g53i.n) return 0;
    GModel *m = g_g53i.m;
    const Cfg *c = &m->c;
    const int D = c->hidden, index = g_g53i.index, K = g_g53i.K, n = g_g53i.rows * K, eid = g_g53i.eids[g_g53i.next++];
    int so[1], tr[1];
    expert_block_read(m, index, &eid, 1, so, tr);
    Slot *slot = &m->ecache[index].s[so[0]];
    slot->used = ++m->clock;
    Mat gate, up, down;
    expert_mats(m, index, slot, &gate, &up, &down);
    int R = 0;
    for (int i = 0; i < n; i++) if (g_g53i.wb[i] != 0.0f && g_g53i.ib[i] == eid) {
        memcpy(g_g53i.xg + (size_t)R * D, g_g53i.x + (size_t)(i / K) * D, (size_t)D * sizeof(float));
        g_g53i.rws[R++] = i;
    }
    if (R) {
        mlp3_rows(g_g53i.tmp, g_g53i.xg, R, &gate, &up, &down, c->swiglu_limit, g_g53i.sg, g_g53i.su);
        for (int r = 0; r < R; r++)
            memcpy(g_g53i.ctb + (size_t)g_g53i.rws[r] * D, g_g53i.tmp + (size_t)r * D, (size_t)D * sizeof(float));
    }
    g_g53i.done[eid] = 1; g_g53i.slot_e[eid] = so[0];
    return g_g53i.next < g_g53i.n;
}
/* the step's job set up before its issue (0: not this step's: a decode row, the job's arrays not to be had) */
static int g53i_begin(GModel *m, int index, const float *x, int rows, int K, const int *ib, const float *wb,
                      float *ctb, float *sg, float *su, float *tmp, float *xg) {
    const int E = m->c.n_experts;
    if (rows < 2 || E < 1) return 0;
    if (g_g53i.cap < E) {
        free(g_g53i.eids); free(g_g53i.slot_e); free(g_g53i.done);
        g_g53i.eids = malloc((size_t)E * sizeof(int)); g_g53i.slot_e = malloc((size_t)E * sizeof(int)); g_g53i.done = malloc((size_t)E);
        g_g53i.cap = g_g53i.eids && g_g53i.slot_e && g_g53i.done ? E : 0;
        if (!g_g53i.cap) return 0;
    }
    if (g_g53i.rcap < rows * K) {
        free(g_g53i.rws);
        g_g53i.rws = malloc((size_t)rows * K * sizeof(int));
        g_g53i.rcap = g_g53i.rws ? rows * K : 0;
        if (!g_g53i.rcap) return 0;
    }
    memset(g_g53i.done, 0, (size_t)E);
    g_g53i.m = m; g_g53i.index = index; g_g53i.x = x; g_g53i.rows = rows; g_g53i.K = K; g_g53i.ib = ib; g_g53i.wb = wb;
    g_g53i.ctb = ctb; g_g53i.sg = sg; g_g53i.su = su; g_g53i.tmp = tmp; g_g53i.xg = xg;
    g_g53i.n = g_g53i.next = 0; g_g53i.on = 1;
    return 1;
}
static void ffn_vk_cpu(GModel *m, int index, const float *x, int rows, int K, const int *ib,
                       const uint8_t *want, float *ctb, float *sg, float *su, float *tmp,
                       float *xg, int note) {
    const Cfg *c = &m->c;
    const int D = c->hidden, n = rows * K, block = g53_room(&m->ecache[index]);   /* the tier's holds stay (#3429) */
    int *uq = malloc((size_t)n * sizeof(int)), *rws = malloc((size_t)rows * sizeof(int));
    int *slot_of = malloc((size_t)block * sizeof(int)), *to_read = malloc((size_t)block * sizeof(int));
    if (!uq || !rws || !slot_of || !to_read) { fprintf(stderr, "OOM in the expert tier's CPU share\n"); exit(1); }
    int nu = 0;
    for (int i = 0; i < n; i++) {
        if (!want[i]) continue;
        int seen = 0;
        for (int j = 0; j < nu; j++) if (uq[j] == ib[i]) { seen = 1; break; }
        if (!seen) uq[nu++] = ib[i];
    }
    LCache *cache = &m->ecache[index];
    for (int base = 0; base < nu; base += block) {
        const int here = base + block <= nu ? block : nu - base;
        expert_block_read(m, index, uq + base, here, slot_of, to_read);
        /* a decode row: the block's experts at once (G53_CPU1), then each one's books and note as below */
        const int at_once = rows == 1 && g53_cpu1_on() && g53_cpu1(m, index, x, uq + base, here, slot_of, want, ib, n, ctb);
        for (int u = 0; u < here; u++) {
            const int eid = uq[base + u];
            Slot *slot = &cache->s[slot_of[u]];
            slot->used = ++m->clock;
            if (at_once) {
                if (note && (!g53_gx_ilv(m, index) || XT(wants)(index, eid))) {
                    VktExpertSrc src = glm53_slot_src(m, index, slot);
                    XT(note)(index, eid, &src);
                    glm53_drop_rows(slot);
                }
                continue;
            }
            Mat gate, up, down;
            expert_mats(m, index, slot, &gate, &up, &down);
            int R = 0;
            for (int i = 0; i < n; i++) if (want[i] && ib[i] == eid) {
                memcpy(xg + (size_t)R * D, x + (size_t)(i / K) * D, (size_t)D * sizeof(float));
                rws[R++] = i;
            }
            mlp3_rows(tmp, xg, R, &gate, &up, &down, c->swiglu_limit, sg, su);
            for (int r = 0; r < R; r++)
                memcpy(ctb + (size_t)rws[r] * D, tmp + (size_t)r * D, (size_t)D * sizeof(float));
            if (note && (!g53_gx_ilv(m, index) || XT(wants)(index, eid))) {   /* converted only for the tier to take */
                VktExpertSrc src = glm53_slot_src(m, index, slot);
                XT(note)(index, eid, &src);
                glm53_drop_rows(slot);
            }
        }
    }
    free(uq); free(rws); free(slot_of); free(to_read);
}
/* ---- G53_FETCH_AHEAD: a decode step's missing experts read while the layer computes the rest ----------
 * ffn_vk_cpu reads the experts neither the tier nor the RAM cache holds (expert_block_read), then
 * computes: the CPU and the device's batch wait for the disk. Here a decode row's misses get their
 * slots on the engine's thread (the least recently used, as expert_block_reserve picks them, after
 * the row's hits are touched so none of them is a victim) and a thread of their own reads them while
 * the CPU computes the hits (G53_FETCH_THREADS readers, 4, each taking the next); then they are
 * computed, before the tier's join, so the device's batch still runs under them. The same products in the same places (ctb by pair), summed in rank order as
 * before. Off by default (G53_FETCH_AHEAD=1 on): on an i5-13500 at 65 W the disk's wait fell but the
 * token took 6% longer, the reads costing the experts' threads more than they saved (t107, t109). */
static int g53fa_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("G53_FETCH_AHEAD"); on = e && *e == '1'; }   /* off: t107/t109 measured it slower */
    return on;
}
#define G53FA_MAX 32
#define G53FA_THREADS 8
/* the readers share one list: each takes the next miss, the last to finish says so */
static struct {
    pthread_mutex_t mx; pthread_cond_t cv, done;
    int started, busy, layer, n, next, finished, ids[G53FA_MAX], slots[G53FA_MAX];
    unsigned gen;
    GModel *m;
} g_g53fa = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0, -1, 0, 0, 0, {0}, {0}, 0, NULL};
static unsigned long long g_g53fa_reads, g_g53fa_steps;
static double g_g53fa_wait_s;
static int g53fa_threads(void) {   /* G53_FETCH_THREADS: the readers (4) */
    static int n = -1;
    if (n < 0) { const char *e = getenv("G53_FETCH_THREADS"); n = e && atoi(e) > 0 ? atoi(e) : 4; if (n > G53FA_THREADS) n = G53FA_THREADS; }
    return n;
}
static void *g53fa_main(void *arg) {
    (void)arg;
    coli_team_unpin_self();   /* not its starter's pinned core */
    unsigned seen = 0;
    pthread_mutex_lock(&g_g53fa.mx);
    for (;;) {
        while (g_g53fa.gen == seen || g_g53fa.next >= g_g53fa.n) {
            if (g_g53fa.gen != seen) seen = g_g53fa.gen;   /* a list already taken: wait for the next */
            pthread_cond_wait(&g_g53fa.cv, &g_g53fa.mx);
        }
        seen = g_g53fa.gen;
        while (g_g53fa.next < g_g53fa.n) {
            const int k = g_g53fa.next++, layer = g_g53fa.layer, eid = g_g53fa.ids[k], slot = g_g53fa.slots[k];
            GModel *m = g_g53fa.m;
            pthread_mutex_unlock(&g_g53fa.mx);
            expert_read(m, layer, eid, &m->ecache[layer].s[slot]);
            pthread_mutex_lock(&g_g53fa.mx);
            if (++g_g53fa.finished == g_g53fa.n) { g_g53fa.busy = 0; pthread_cond_broadcast(&g_g53fa.done); }
        }
    }
    return NULL;
}
/* the misses of layer (ids, their reserved slots) to the readers: 0 when none could start */
static int g53fa_post(GModel *m, int layer, const int *ids, const int *slots, int n) {
    pthread_mutex_lock(&g_g53fa.mx);
    while (g_g53fa.started < g53fa_threads()) {
        pthread_t th;
        if (pthread_create(&th, NULL, g53fa_main, NULL) != 0) break;
        pthread_detach(th);
        g_g53fa.started++;
    }
    if (!g_g53fa.started) { pthread_mutex_unlock(&g_g53fa.mx); return 0; }
    g_g53fa.m = m; g_g53fa.layer = layer; g_g53fa.n = n; g_g53fa.next = 0; g_g53fa.finished = 0;
    memcpy(g_g53fa.ids, ids, (size_t)n * sizeof(int)); memcpy(g_g53fa.slots, slots, (size_t)n * sizeof(int));
    g_g53fa.busy = 1; g_g53fa.gen++;
    pthread_cond_broadcast(&g_g53fa.cv);
    pthread_mutex_unlock(&g_g53fa.mx);
    g_g53fa_reads += (unsigned long long)n; g_g53fa_steps++;
    return 1;
}
static void g53fa_wait(GModel *m) {
    const double t0 = now_s();
    pthread_mutex_lock(&g_g53fa.mx);
    while (g_g53fa.busy) pthread_cond_wait(&g_g53fa.done, &g_g53fa.mx);
    pthread_mutex_unlock(&g_g53fa.mx);
    const double w = now_s() - t0;
    g_g53fa_wait_s += w; m->t_disk += w;
}
/* a decode row's wanted pairs (want[0..n), ids ib) split: those whose expert the RAM cache holds stay
 * in want, the others move to late with their slots reserved and posted to the thread. The number of
 * misses posted; 0 leaves want as it was. */
static int g53fa_split(GModel *m, int index, const int *ib, int n, uint8_t *want, uint8_t *late) {
    LCache *cache = &m->ecache[index];
    int miss[G53FA_MAX], nm = 0;
    for (int i = 0; i < n; i++) {
        late[i] = 0;
        if (!want[i]) continue;
        int found = 0;
        for (int j = 0; j < cache->n && !found; j++)
            if (cache->s[j].eid == ib[i]) { cache->s[j].used = ++m->clock; found = 1; }   /* a hit: not a victim below */
        if (found) continue;
        int dup = 0;
        for (int k = 0; k < nm; k++) if (miss[k] == ib[i]) dup = 1;
        if (!dup && nm < G53FA_MAX) miss[nm++] = ib[i];
    }
    if (nm < 1 || nm > g53_room(cache) / 2) return 0;   /* nothing to read, or too much of the cache to hold back */
    int slots[G53FA_MAX];
    for (int k = 0; k < nm; k++) {   /* expert_block_reserve's victim, without its hit mark (ffn_vk_cpu makes it later) */
        Slot *victim;
        if (cache->n < cache->cap) victim = &cache->s[cache->n++];
        else victim = &cache->s[g53_victim(m, cache, index, 1)];
        victim->used = ++m->clock;
        victim->eid = -1;
        slots[k] = (int)(victim - cache->s);
    }
    if (!g53fa_post(m, index, miss, slots, nm)) {
        for (int k = 0; k < nm; k++) expert_read(m, index, miss[k], &cache->s[slots[k]]);   /* no thread: read here */
        return 0;
    }
    for (int i = 0; i < n; i++)
        if (want[i]) for (int k = 0; k < nm; k++) if (ib[i] == miss[k]) { want[i] = 0; late[i] = 1; break; }
    return nm;
}

static void ffn_layer_vk(GModel *m, int index, const float *x, int tokens, const int *chosen,
                         const float *weight, float *out, float *sg, float *su, float *tmp, float *xg) {
    const Cfg *c = &m->c;
    const int D = c->hidden, K = c->topk, B = XT(step_rows)(tokens, GLM53_VK_ROWS), nmax = B * K;   /* a whole prompt chunk when the tier streams */
    uint8_t *taken = calloc((size_t)nmax, 1), *want = calloc((size_t)nmax, 1);
    const float **dev = malloc((size_t)nmax * sizeof(*dev));
    float *ctb = malloc((size_t)nmax * D * sizeof(float));
    if (!taken || !want || !dev || !ctb) { fprintf(stderr, "OOM in the expert tier\n"); exit(1); }
    /* the first MoE layer of a forward pass: the tier cannot tell this from the layer
     * index alone when there is one MoE layer (the tiny fixtures) */
    if (index == (c->first_dense > m->layer_begin ? c->first_dense : m->layer_begin)) XT(begin_forward)();
    for (int t0 = 0; t0 < tokens; t0 += B) {
        const int rows = tokens - t0 < B ? tokens - t0 : B, n = rows * K;
        const float *xb = x + (size_t)t0 * D;
        const int *ib = chosen + (size_t)t0 * K;
        const float *wb = weight + (size_t)t0 * K;
        double tp = g53p_on() && rows == 1 ? now_s() : 0;
        double tq = g53p_on() && rows > 1 ? now_s() : 0, tq1;
        const int idle = g53i_begin(m, index, xb, rows, K, ib, wb, ctb, sg, su, tmp, xg);   /* COLI_VK_TIER_IDLE */
        const int ndev = XT(issue)(index, xb, rows, K, ib, taken);   /* returns at once */
        g_g53i.on = 0;
        if (tp) G53P_MARK(G53P_ISSUE, tp);
        if (tq) { tq1 = now_s(); m->t_xissue += tq1 - tq; tq = tq1; }
        for (int i = 0; i < n; i++) {
            if (taken[i]) ehit_mark(m, index, ib[i]);
            want[i] = !taken[i] && wb[i] != 0.0f;    /* ffn_layer skips a zero weight too */
        }
        if (idle && g_g53i.next) {   /* the experts computed while the issue waited: not again; their notes now */
            for (int i = 0; i < n; i++) if (want[i] && g_g53i.done[ib[i]]) want[i] = 0;
            for (int u = 0; u < g_g53i.next; u++) {
                const int eid = g_g53i.eids[u];
                Slot *slot = &m->ecache[index].s[g_g53i.slot_e[eid]];
                if (slot->eid == eid && (!g53_gx_ilv(m, index) || XT(wants)(index, eid))) {
                    VktExpertSrc src = glm53_slot_src(m, index, slot);
                    XT(note)(index, eid, &src);
                    glm53_drop_rows(slot);
                }
            }
        }
        uint8_t late[G53FA_MAX];
        const int fa = rows == 1 && n <= G53FA_MAX && g53fa_on() ? g53fa_split(m, index, ib, n, want, late) : 0;
        ffn_vk_cpu(m, index, xb, rows, K, ib, want, ctb, sg, su, tmp, xg, 1);
        if (fa) {   /* the misses, read meanwhile: computed before the join, while the device still works
                     * (after it, t107: the disk's wait fell ~10 ms a token and the token took 6% longer) */
            g53fa_wait(m);
            ffn_vk_cpu(m, index, xb, rows, K, ib, late, ctb, sg, su, tmp, xg, 1);
            m->hits -= fa;   /* expert_read counted them as misses; ffn_vk_cpu's lookups found them */
        }
        if (tp) G53P_MARK(G53P_CPU, tp);
        if (tq) { tq1 = now_s(); m->t_xcpu += tq1 - tq; tq = tq1; }
        const int joined = ndev ? XT(join)(dev) : 1;
        if (tp) G53P_MARK(G53P_JOIN, tp);
        if (tq) { tq1 = now_s(); m->t_xjoin += tq1 - tq; tq = tq1; }
        if (!joined) {                              /* the batch failed (the tier stops): those pairs here */
            for (int i = 0; i < n; i++) want[i] = taken[i] && wb[i] != 0.0f;
            ffn_vk_cpu(m, index, xb, rows, K, ib, want, ctb, sg, su, tmp, xg, 0);
            memset(taken, 0, (size_t)n);
        }
        #pragma omp parallel for schedule(static) if (rows > 8)   /* a row's ranks in order: the same sums */
        for (int t = 0; t < rows; t++) {
            float *dst = out + (size_t)(t0 + t) * D;
            for (int k = 0; k < K; k++) {
                const int i = t * K + k;
                const float scale = wb[i];
                if (scale == 0.0f) continue;
                const float *src = taken[i] ? dev[i] : ctb + (size_t)i * D;
                for (int d = 0; d < D; d++) dst[d] += scale * src[d];
            }
        }
        if (tp) G53P_MARK(G53P_SUM, tp);
        if (tq) m->t_xsum += now_s() - tq;
    }
    free(taken); free(want); free(dev); free(ctb);
}
#endif

/* The checkpoint nests the text model under the vision wrapper; a text-only
 * export does not. Chosen once, from a tensor both forms carry. */
static void glm53_pick_prefix(GModel *m) {
    char probe[256];
    snprintf(m->prefix, sizeof(m->prefix), "model.language_model.");
    snprintf(probe, sizeof(probe), "%sembed_tokens.weight", m->prefix);
    if (!st_find(&m->S, probe)) snprintf(m->prefix, sizeof(m->prefix), "model.");
}

/* ---------- cluster: routed experts served by other machines ----------
 *
 * The same idea as colibri.c's expert workers (CLUSTER_WORKERS on the
 * coordinator, EXPERT_WORKER=1 on each worker), for this engine's own expert
 * loader. The coordinator keeps everything but the routed experts: attention,
 * the router and the shared expert. For each MoE layer it sends every worker
 * the token rows of the experts that worker owns, and adds the outputs back in
 * exactly the order the local loop would. With the same kernels on both ends a
 * cluster run is therefore bit-for-bit the local run.
 *
 * Ownership is a deterministic weighted hash of (layer, expert), like the
 * mirror's, so an expert always lands on the same worker and that worker's RAM
 * cache keeps it warm. The weights come from COLI_CLUSTER_WEIGHTS, else from
 * the disk bandwidth each worker measures and reports when it connects: with
 * equal shares every layer would wait on the slowest disk.
 *
 * Every request goes out before any reply is read, so all the workers' disks
 * read at the same time instead of taking turns. */
#if !defined(_WIN32)
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <fcntl.h>
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0                      /* macOS: SO_NOSIGPIPE on the socket */
#endif

/* Wire format. Header fields are network-order u32; activations are raw
 * little-endian f32, as in colibri.c. A different magic from colibri.c's
 * COLIEX01 keeps the two engines from ever talking to each other.
 *   request:  magic, version, layer, hidden, moe_inter, n,
 *             n x { eid, rows, rows*hidden f32 }
 *   reply:    magic, version, status, n, n x { eid, rows, rows*hidden f32 }
 * layer == HELLO is the handshake: n is 0 and the reply carries the worker's
 * model shape and routing weight instead of items. */
#define GLM53_CLUSTER_MAGIC   "COLIG53X"
#define GLM53_CLUSTER_VERSION 1u
#define GLM53_CLUSTER_HELLO   0xFFFFFFFFu
#define GLM53_CLUSTER_MAX     16
#define GLM53_CLUSTER_MAX_ROWS 65536u        /* token rows in one request, all items */
#define GLM53_CLUSTER_CHUNK   1024            /* default prefill chunk with workers, tokens */

typedef struct {
    int fd, port, weight;
    char host[256];
    uint64_t requests, rows;
    double t_reply;                         /* sum of send-to-reply times, s */
} Glm53Worker;

static Glm53Worker g_glm53_workers[GLM53_CLUSTER_MAX];
static int g_glm53_cluster_n = 0;
static int g_glm53_cluster_cut[GLM53_CLUSTER_MAX];
static int g_glm53_net_timed_out = 0;       /* the last glm53_net_io failure was a deadline */

/* GLM53_CLUSTER_TIMEOUT: the seconds a connection, a message or a layer's
 * reply may take before that is an error (default 120, generous for a worker
 * reading a prefill chunk's experts off a slow disk). Nothing in the cluster
 * waits without one, except a worker between two requests of a coordinator
 * that completed the handshake: a serve waits for its next prompt as long as
 * it likes, and a dead coordinator is found by TCP keepalive instead. */
#define GLM53_CLUSTER_TIMEOUT_DEFAULT 120
static int glm53_cluster_timeout_s(void) {
    static int seconds = 0;
    if (!seconds) {
        const char *env = getenv("GLM53_CLUSTER_TIMEOUT");
        const int given = env && *env ? atoi(env) : 0;
        seconds = given > 0 ? given : GLM53_CLUSTER_TIMEOUT_DEFAULT;
    }
    return seconds;
}

static int glm53_net_io(int fd, void *buf, size_t n, int write_mode) {
    char *p = buf;
    while (n) {
        ssize_t r = write_mode ? send(fd, p, n, MSG_NOSIGNAL) : recv(fd, p, n, MSG_WAITALL);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            /* SO_RCVTIMEO/SO_SNDTIMEO: the message stopped making progress */
            g_glm53_net_timed_out = r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
            return -1;
        }
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int glm53_net_put(int fd, const uint32_t *v, int n) {
    uint32_t wire[8];
    for (int i = 0; i < n; i++) wire[i] = htonl(v[i]);
    return glm53_net_io(fd, wire, (size_t)n * sizeof(uint32_t), 1);
}

static int glm53_net_get(int fd, uint32_t *v, int n) {
    if (glm53_net_io(fd, v, (size_t)n * sizeof(uint32_t), 0)) return -1;
    for (int i = 0; i < n; i++) v[i] = ntohl(v[i]);
    return 0;
}

static void glm53_net_socket_opts(int fd) {
    int yes = 1;
    /* One small message per layer each way: Nagle plus delayed ACKs would add
     * tens of milliseconds to every layer of every token. */
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
    /* A message that stalls for the deadline fails instead of hanging. */
    const int seconds = glm53_cluster_timeout_s();
    struct timeval tv = { seconds, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    /* A peer that vanished without closing (power, cable) is noticed in about
     * two deadlines, so a worker gets its port back from a dead coordinator. */
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &yes, sizeof(yes));
    const int interval = seconds / 4 > 0 ? seconds / 4 : 1, count = 3;
#ifdef TCP_KEEPIDLE
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &seconds, sizeof(seconds));
#elif defined(TCP_KEEPALIVE)
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &seconds, sizeof(seconds));   /* macOS */
#endif
#ifdef TCP_KEEPINTVL
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval, sizeof(interval));
#endif
#ifdef TCP_KEEPCNT
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &count, sizeof(count));
#endif
}

/* connect() within the deadline: non-blocking, then poll for the result. A
 * host that drops SYNs would otherwise hold the coordinator for the kernel's
 * retry schedule, minutes on Linux. */
static int glm53_connect_within(int fd, const struct sockaddr *sa, socklen_t len) {
    const int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK)) return -1;
    int rc = connect(fd, sa, len);
    if (rc && errno == EINPROGRESS) {
        struct pollfd pf = { fd, POLLOUT, 0 };
        do rc = poll(&pf, 1, 1000 * glm53_cluster_timeout_s()); while (rc < 0 && errno == EINTR);
        if (rc == 0) { errno = ETIMEDOUT; rc = -1; }
        else if (rc > 0) {
            int err = 0;
            socklen_t err_len = sizeof(err);
            rc = getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &err_len);
            if (!rc && err) { errno = err; rc = -1; }
        }
    }
    const int saved = errno;
    if (fcntl(fd, F_SETFL, flags)) return -1;
    errno = saved;
    return rc;
}

/* Which worker owns (layer, eid). The constants differ from the mirror's so
 * that a worker's own mirror split is not correlated with the experts it was
 * given. */
static int glm53_cluster_owner(int layer, int eid) {
    uint32_t h = (uint32_t)layer * 0x85EBCA6Bu ^ (uint32_t)eid * 0xC2B2AE35u;
    h ^= h >> 16;
    h *= 0x45d9f3bu;
    h ^= h >> 16;
    const int hv = (int)(h & 255);
    int w = 0;
    while (w < g_glm53_cluster_n - 1 && hv >= g_glm53_cluster_cut[w]) w++;
    return w;
}

static void glm53_cluster_set_cuts(void) {
    long total = 0, accum = 0;
    for (int w = 0; w < g_glm53_cluster_n; w++) total += g_glm53_workers[w].weight;
    for (int w = 0; w < g_glm53_cluster_n; w++) {
        accum += g_glm53_workers[w].weight;
        int cut = (int)((256L * accum + total / 2) / total);
        g_glm53_cluster_cut[w] = cut < 0 ? 0 : cut > 256 ? 256 : cut;
    }
    g_glm53_cluster_cut[g_glm53_cluster_n - 1] = 256;
}

static int glm53_cluster_connect(const char *spec, Glm53Worker *w) {
    char host[256];
    snprintf(host, sizeof(host), "%s", spec);
    char *colon = strrchr(host, ':');
    if (!colon || colon == host || !colon[1]) return -1;
    *colon = 0;
    const int port = atoi(colon + 1);
    if (port < 1 || port > 65535) return -1;
    char service[16];
    snprintf(service, sizeof(service), "%d", port);
    struct addrinfo hint, *found = NULL;
    memset(&hint, 0, sizeof(hint));
    hint.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, service, &hint, &found)) return -1;
    int fd = -1, err = 0;
    for (struct addrinfo *a = found; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        if (!glm53_connect_within(fd, a->ai_addr, a->ai_addrlen)) break;
        err = errno;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(found);
    if (fd < 0) { errno = err; return -1; }
    glm53_net_socket_opts(fd);
    memset(w, 0, sizeof(*w));
    w->fd = fd;
    w->port = port;
    snprintf(w->host, sizeof(w->host), "%s", host);
    return 0;
}

/* Handshake: the worker must hold the same model shape, and says how fast its
 * disk is. Returns 0 on success. */
static int glm53_cluster_hello(const GModel *m, Glm53Worker *w) {
    const Cfg *c = &m->c;
    const uint32_t request[5] = { GLM53_CLUSTER_VERSION, GLM53_CLUSTER_HELLO,
                                  (uint32_t)c->hidden, (uint32_t)c->moe_inter, 0 };
    char magic[8];
    uint32_t head[3], shape[5];
    if (glm53_net_io(w->fd, GLM53_CLUSTER_MAGIC, 8, 1) || glm53_net_put(w->fd, request, 5) ||
        glm53_net_io(w->fd, magic, 8, 0) || memcmp(magic, GLM53_CLUSTER_MAGIC, 8) ||
        glm53_net_get(w->fd, head, 3) || head[0] != GLM53_CLUSTER_VERSION || head[1] != 0 ||
        glm53_net_get(w->fd, shape, 5))
        return -1;
    if (shape[0] != (uint32_t)c->n_layers || shape[1] != (uint32_t)c->n_experts ||
        shape[2] != (uint32_t)c->first_dense || shape[3] != (uint32_t)m->e_slot) {
        fprintf(stderr, "[CLUSTER] worker %s:%d holds a different model "
                        "(%u layers, %u experts, %u-byte experts)\n",
                w->host, w->port, shape[0], shape[1], shape[3]);
        return -1;
    }
    w->weight = shape[4] > 0 ? (int)shape[4] : 1;
    return 0;
}

/* GLM53_VERBOSE: unset or empty is 0, a number is itself, anything else 1. */
static int glm53_verbose_level(void) {
    const char *v = getenv("GLM53_VERBOSE");
    if (!v || !*v) return 0;
    const int n = atoi(v);
    return n > 0 ? n : 1;
}

static void glm53_cluster_report(void) {
    if (!glm53_verbose_level()) return;
    for (int w = 0; w < g_glm53_cluster_n; w++) {
        const Glm53Worker *k = &g_glm53_workers[w];
        fprintf(stderr, "[CLUSTER] %s:%d: %llu requests, %llu rows, %.1f ms mean reply\n",
                k->host, k->port, (unsigned long long)k->requests,
                (unsigned long long)k->rows,
                k->requests ? 1e3 * k->t_reply / (double)k->requests : 0.0);
    }
}

static void glm53_cluster_close(void) {
    glm53_cluster_report();
    for (int w = 0; w < g_glm53_cluster_n; w++) close(g_glm53_workers[w].fd);
    g_glm53_cluster_n = 0;
}

static void glm53_cluster_init(GModel *m) {
    const char *list = getenv("CLUSTER_WORKERS");
    if (!list || !*list || g_glm53_cluster_n) return;
    if (!m->streaming) {
        fprintf(stderr, "[CLUSTER] CLUSTER_WORKERS ignored: this checkpoint's experts are "
                        "resident, and workers serve only streamed (int4) experts\n");
        return;
    }
    /* COLI_CLUSTER_WEIGHTS: one positive integer per listed worker, in order.
     * It wins over what the workers measure. */
    int given[GLM53_CLUSTER_MAX] = {0}, n_given = 0;
    const char *wenv = getenv("COLI_CLUSTER_WEIGHTS");
    for (const char *q = wenv; q && *q && n_given < GLM53_CLUSTER_MAX;) {
        char *end = NULL;
        long v = strtol(q, &end, 10);
        if (end == q || v <= 0 || v > 1000000) { n_given = -1; break; }
        given[n_given++] = (int)v;
        q = *end == ',' ? end + 1 : end;
        if (*end && *end != ',') { n_given = -1; break; }
    }
    char *copy = strdup(list), *save = NULL;
    int listed = 0;
    for (char *tok = strtok_r(copy, ",", &save); tok; tok = strtok_r(NULL, ",", &save), listed++) {
        while (*tok == ' ' || *tok == '\t') tok++;
        if (g_glm53_cluster_n == GLM53_CLUSTER_MAX) {
            fprintf(stderr, "[CLUSTER] more than %d workers listed; ignoring %s\n",
                    GLM53_CLUSTER_MAX, tok);
            continue;
        }
        Glm53Worker *w = &g_glm53_workers[g_glm53_cluster_n];
        if (glm53_cluster_connect(tok, w)) {
            fprintf(stderr, "[CLUSTER] cannot connect to expert worker %s (%s)\n", tok,
                    errno ? strerror(errno) : "bad HOST:PORT");
            continue;
        }
        if (glm53_cluster_hello(m, w)) {
            fprintf(stderr, "[CLUSTER] expert worker %s refused the handshake\n", tok);
            close(w->fd);
            continue;
        }
        if (n_given > 0 && listed < n_given) w->weight = given[listed];
        g_glm53_cluster_n++;
    }
    free(copy);
    if (n_given != 0 && n_given != listed)
        fprintf(stderr, "[CLUSTER] COLI_CLUSTER_WEIGHTS='%s' does not give one positive "
                        "weight per listed worker; using what the workers measured\n", wenv);
    if (g_glm53_cluster_n < 1) {
        fprintf(stderr, "[CLUSTER] no expert workers reachable\n");
        exit(1);
    }
    glm53_cluster_set_cuts();
    fprintf(stderr, "[CLUSTER] coordinator connected to %d expert worker(s) | routing",
            g_glm53_cluster_n);
    for (int w = 0, prev = 0; w < g_glm53_cluster_n; w++) {
        fprintf(stderr, "%s %s:%d %d%%", w ? " /" : "", g_glm53_workers[w].host,
                g_glm53_workers[w].port,
                (int)((100L * (g_glm53_cluster_cut[w] - prev) + 128) / 256));
        prev = g_glm53_cluster_cut[w];
    }
    fprintf(stderr, " (%s)\n", n_given > 0 && n_given == listed
                                   ? "COLI_CLUSTER_WEIGHTS" : "worker disk probes");
    atexit(glm53_cluster_close);
}

/* The gate of token t for expert eid, found the way the local loop finds it:
 * the first match among the token's top-k, 0 when there is none. */
static float glm53_gate(const int *chosen, const float *weight, int topk, int t, int eid) {
    for (int k = 0; k < topk; k++)
        if (chosen[(size_t)t * topk + k] == eid) return weight[(size_t)t * topk + k];
    return 0.0f;
}

static void glm53_cluster_no_answer(const Glm53Worker *w, int layer) {
    fprintf(stderr, "[CLUSTER] expert worker %s:%d did not answer in %d s during layer %d "
                    "(GLM53_CLUSTER_TIMEOUT)\n",
            w->host, w->port, glm53_cluster_timeout_s(), layer);
    exit(1);
}

static void glm53_cluster_fail(const Glm53Worker *w, int layer) {
    if (g_glm53_net_timed_out) glm53_cluster_no_answer(w, layer);
    fprintf(stderr, "[CLUSTER] expert worker %s:%d failed during layer %d\n",
            w->host, w->port, layer);
    exit(1);
}

/* The routed experts of one layer, on the workers. ids is the union of the
 * chosen experts in first-use order; the result is added to out in that same
 * order, token by token, exactly as ffn_layer's CPU loop adds it. */
static void glm53_cluster_moe(GModel *m, int layer, const float *x, int tokens,
                              const int *chosen, const float *weight,
                              const int *ids, int n_ids, float *out) {
    if (n_ids < 1) return;                  /* nothing routed: also keeps the casts below non-negative */
    const Cfg *c = &m->c;
    const int D = c->hidden, topk = c->topk;
    int *owner = malloc((size_t)n_ids * sizeof(int));
    int *rows = calloc((size_t)n_ids, sizeof(int));
    float **y = calloc((size_t)n_ids, sizeof(float *));
    int items[GLM53_CLUSTER_MAX] = {0}, wrows[GLM53_CLUSTER_MAX] = {0};
    double reply_ms[GLM53_CLUSTER_MAX] = {0};
    if (!owner || !rows || !y) { fprintf(stderr, "OOM in cluster MoE\n"); exit(1); }
    for (int i = 0; i < n_ids; i++) {
        owner[i] = glm53_cluster_owner(layer, ids[i]);
        for (int t = 0; t < tokens; t++)
            if (glm53_gate(chosen, weight, topk, t, ids[i]) != 0.0f) rows[i]++;
        if (rows[i]) { items[owner[i]]++; wrows[owner[i]] += rows[i]; }
    }

    /* every request first, so the workers read their disks at once */
    const double t0 = now_s();
    for (int w = 0; w < g_glm53_cluster_n; w++) {
        if (!items[w]) continue;
        Glm53Worker *k = &g_glm53_workers[w];
        const uint32_t head[5] = { GLM53_CLUSTER_VERSION, (uint32_t)layer, (uint32_t)D,
                                   (uint32_t)c->moe_inter, (uint32_t)items[w] };
        if (glm53_net_io(k->fd, GLM53_CLUSTER_MAGIC, 8, 1) || glm53_net_put(k->fd, head, 5))
            glm53_cluster_fail(k, layer);
        for (int i = 0; i < n_ids; i++) {
            if (owner[i] != w || !rows[i]) continue;
            const uint32_t item[2] = { (uint32_t)ids[i], (uint32_t)rows[i] };
            if (glm53_net_put(k->fd, item, 2)) glm53_cluster_fail(k, layer);
            for (int t = 0; t < tokens; t++)
                if (glm53_gate(chosen, weight, topk, t, ids[i]) != 0.0f &&
                    glm53_net_io(k->fd, (void *)(x + (size_t)t * D), (size_t)D * sizeof(float), 1))
                    glm53_cluster_fail(k, layer);
        }
        k->requests++;
    }

    /* replies in whatever order they are ready, so the times are honest */
    int pending = 0;
    for (int w = 0; w < g_glm53_cluster_n; w++) pending += items[w] > 0;
    int done[GLM53_CLUSTER_MAX] = {0};
    while (pending) {
        struct pollfd pf[GLM53_CLUSTER_MAX];
        int who[GLM53_CLUSTER_MAX], np = 0;
        for (int w = 0; w < g_glm53_cluster_n; w++)
            if (items[w] && !done[w]) {
                pf[np].fd = g_glm53_workers[w].fd;
                pf[np].events = POLLIN;
                pf[np].revents = 0;
                who[np++] = w;
            }
        const int ready = poll(pf, (nfds_t)np, 1000 * glm53_cluster_timeout_s());
        if (ready < 0) {
            if (errno == EINTR) continue;
            glm53_cluster_fail(&g_glm53_workers[who[0]], layer);
        }
        if (ready == 0) glm53_cluster_no_answer(&g_glm53_workers[who[0]], layer);
        for (int p = 0; p < np; p++) {
            if (!pf[p].revents) continue;
            const int w = who[p];
            Glm53Worker *k = &g_glm53_workers[w];
            char magic[8];
            uint32_t head[3];
            if (glm53_net_io(k->fd, magic, 8, 0) || memcmp(magic, GLM53_CLUSTER_MAGIC, 8) ||
                glm53_net_get(k->fd, head, 3) || head[0] != GLM53_CLUSTER_VERSION ||
                head[1] != 0 || head[2] != (uint32_t)items[w])
                glm53_cluster_fail(k, layer);
            for (int i = 0; i < n_ids; i++) {           /* replies keep request order */
                if (owner[i] != w || !rows[i]) continue;
                uint32_t item[2];
                if (glm53_net_get(k->fd, item, 2) || item[0] != (uint32_t)ids[i] ||
                    item[1] != (uint32_t)rows[i])
                    glm53_cluster_fail(k, layer);
                y[i] = malloc((size_t)rows[i] * D * sizeof(float));
                if (!y[i]) { fprintf(stderr, "OOM in cluster MoE\n"); exit(1); }
                if (glm53_net_io(k->fd, y[i], (size_t)rows[i] * D * sizeof(float), 0))
                    glm53_cluster_fail(k, layer);
                k->rows += (uint64_t)rows[i];
            }
            reply_ms[w] = 1e3 * (now_s() - t0);
            k->t_reply += reply_ms[w] / 1e3;
            done[w] = 1;
            pending--;
        }
    }
    /* GLM53_VERBOSE=2: what each worker was asked this layer and how long it
     * took, and the wait for the slowest, which is what the layer cost. The
     * numbers to set COLI_CLUSTER_WEIGHTS by. */
    if (glm53_verbose_level() >= 2) {
        double worst = 0.0;
        fprintf(stderr, "[CLUSTER] layer %d:", layer);
        for (int w = 0; w < g_glm53_cluster_n; w++) {
            if (!items[w]) continue;
            fprintf(stderr, " %s:%d %d rows %.0f ms", g_glm53_workers[w].host,
                    g_glm53_workers[w].port, wrows[w], reply_ms[w]);
            if (reply_ms[w] > worst) worst = reply_ms[w];
        }
        fprintf(stderr, " | waited %.0f ms\n", worst);
    }

    for (int i = 0; i < n_ids; i++) {
        if (!rows[i]) continue;
        for (int t = 0, r = 0; t < tokens; t++) {
            const float scale = glm53_gate(chosen, weight, topk, t, ids[i]);
            if (scale == 0.0f) continue;
            const float *src = y[i] + (size_t)r++ * D;
            float *dst = out + (size_t)t * D;
            for (int d = 0; d < D; d++) dst[d] += scale * src[d];
        }
        free(y[i]);
    }
    free(y); free(rows); free(owner);
}

/* Read-ahead for the worker: the next block's experts are read by a few
 * threads while the current block is computed, so the disk and the CPU work
 * at the same time instead of in turn. The slots were reserved beforehand on
 * the calling thread; these threads only fill them. */
#define GLM53_READAHEAD_THREADS 4
typedef struct {
    GModel *m;
    int layer, reads, next;
    const int *ids, *slot_of, *to_read;
    pthread_t thread[GLM53_READAHEAD_THREADS];
    int started;
    double t0;
} Glm53Readahead;

static void *glm53_readahead_run(void *arg) {
    coli_team_unpin_only();   /* not its starter's pinned core (a short-lived thread: its id not kept) */
    Glm53Readahead *r = arg;
    LCache *cache = &r->m->ecache[r->layer];
    for (;;) {
        const int k = __atomic_fetch_add(&r->next, 1, __ATOMIC_RELAXED);
        if (k >= r->reads) break;
        const int i = r->to_read[k];
        expert_read(r->m, r->layer, r->ids[i], &cache->s[r->slot_of[i]]);
    }
    return NULL;
}

static void glm53_readahead_start(Glm53Readahead *r) {
    r->next = 0;
    r->started = 0;
    r->t0 = now_s();
    const int n = r->reads < GLM53_READAHEAD_THREADS ? r->reads : GLM53_READAHEAD_THREADS;
    for (int t = 0; t < n; t++)
        if (!pthread_create(&r->thread[t], NULL, glm53_readahead_run, r)) r->started++;
    if (!r->started) glm53_readahead_run(r);      /* no threads: read in place */
}

static void glm53_readahead_join(Glm53Readahead *r) {
    for (int t = 0; t < r->started; t++) pthread_join(r->thread[t], NULL);
    r->started = 0;
    r->m->t_disk += now_s() - r->t0;
}

/* One request on an accepted connection. Returns 0 to keep serving, -1 to drop
 * the connection. *established is set once the client has completed the
 * handshake: until then it has one deadline to send a message, so that a
 * client that connects and says nothing cannot keep the port from the real
 * coordinator; after it, the pause between two requests is the coordinator's
 * business (a serve waiting for its next prompt). */
static int glm53_worker_serve_one(GModel *m, int fd, int weight, int *established) {
    const Cfg *c = &m->c;
    const int D = c->hidden, I = c->moe_inter;
    char magic[8];
    uint32_t head[5];
    for (;;) {
        struct pollfd pf = { fd, POLLIN, 0 };
        const int ready = poll(&pf, 1, *established ? -1 : 1000 * glm53_cluster_timeout_s());
        if (ready > 0) break;
        if (ready < 0 && errno == EINTR) continue;
        if (ready == 0)
            fprintf(stderr, "[CLUSTER] dropping a client: no handshake in %d s\n",
                    glm53_cluster_timeout_s());
        return -1;
    }
    if (glm53_net_io(fd, magic, 8, 0)) return -1;
    if (memcmp(magic, GLM53_CLUSTER_MAGIC, 8) || glm53_net_get(fd, head, 5) ||
        head[0] != GLM53_CLUSTER_VERSION || head[2] != (uint32_t)D || head[3] != (uint32_t)I) {
        fprintf(stderr, "[CLUSTER] dropping a client: not a GLM-5.3 coordinator for this model\n");
        return -1;
    }
    const uint32_t layer = head[1], n = head[4];
    if (layer == GLM53_CLUSTER_HELLO) {
        const uint32_t reply[3] = { GLM53_CLUSTER_VERSION, 0, 0 };
        const uint32_t shape[5] = { (uint32_t)c->n_layers, (uint32_t)c->n_experts,
                                    (uint32_t)c->first_dense, (uint32_t)m->e_slot,
                                    (uint32_t)weight };
        if (glm53_net_io(fd, GLM53_CLUSTER_MAGIC, 8, 1) || glm53_net_put(fd, reply, 3) ||
            glm53_net_put(fd, shape, 5))
            return -1;
        *established = 1;
        return 0;
    }
    if (layer < (uint32_t)c->first_dense || layer >= (uint32_t)c->n_layers ||
        n < 1 || n > (uint32_t)c->n_experts) {
        fprintf(stderr, "[CLUSTER] dropping a client: bad request (layer %u, %u experts)\n",
                layer, n);
        return -1;
    }
    int *eid = malloc(n * sizeof(int)), *nr = malloc(n * sizeof(int));
    float **in = calloc(n, sizeof(float *));
    int bad = !eid || !nr || !in;
    /* The rows of a whole request are bounded, not just each item's: the
     * buffers are allocated from the header before the data arrives, so a
     * bad header must not be able to ask for n_experts x 65536 rows. The cap
     * is one prefill chunk of 8192 tokens at top-8. */
    uint64_t total_rows = 0;
    for (uint32_t j = 0; j < n && !bad; j++) {
        uint32_t item[2];
        if (glm53_net_get(fd, item, 2) || item[0] >= (uint32_t)c->n_experts ||
            item[1] < 1 || item[1] > GLM53_CLUSTER_MAX_ROWS ||
            (total_rows += item[1]) > GLM53_CLUSTER_MAX_ROWS) { bad = 1; break; }
        for (uint32_t k = 0; k < j; k++)
            if (eid[k] == (int)item[0]) bad = 1;         /* the slot plan needs distinct ids */
        eid[j] = (int)item[0];
        nr[j] = (int)item[1];
        in[j] = malloc((size_t)nr[j] * D * sizeof(float));
        if (bad || !in[j] || glm53_net_io(fd, in[j], (size_t)nr[j] * D * sizeof(float), 0))
            bad = 1;
    }
    const uint32_t reply[3] = { GLM53_CLUSTER_VERSION, 0, n };
    if (!bad && (glm53_net_io(fd, GLM53_CLUSTER_MAGIC, 8, 1) || glm53_net_put(fd, reply, 3)))
        bad = 1;

    /* Blocks of half the layer's slots: one block is computed while the next
     * is read into the other half. The victims for the next block are the
     * least recently used slots, which the block being computed (reserved
     * just before, so most recently) never is. With one slot there is no
     * second half and the blocks run in turn. */
    LCache *cache = &m->ecache[layer];
    const int room = g53_room(cache);   /* the Vulkan tier's holds stay where they are (#3429) */
    const int block = room >= 2 ? room / 2 : 1;
    const int overlap = room >= 2;
    int *slot_of = malloc((size_t)2 * block * sizeof(int));
    int *to_read = malloc((size_t)2 * block * sizeof(int));
    int wide = I;
    float *sg = malloc((size_t)wide * sizeof(float)), *su = malloc((size_t)wide * sizeof(float));
    float *y = NULL;
    size_t y_cap = 0;
    if (!slot_of || !to_read || !sg || !su) bad = 1;
    Glm53Readahead ahead = { .m = m, .layer = (int)layer };
    int in_flight = 0;                    /* a block's reads are running */
    if (!bad && overlap) {
        const int first = block <= (int)n ? block : (int)n;
        ahead.ids = eid; ahead.slot_of = slot_of; ahead.to_read = to_read;
        ahead.reads = expert_block_reserve(m, (int)layer, eid, first, slot_of, to_read);
        glm53_readahead_start(&ahead);
        in_flight = 1;
    }
    for (int base = 0, half = 0; base < (int)n && !bad; base += block, half ^= 1) {
        const int here = base + block <= (int)n ? block : (int)n - base;
        int *mine = slot_of + (size_t)half * block;
        if (overlap) {
            glm53_readahead_join(&ahead);     /* this block is now in its slots */
            in_flight = 0;
            const int next = base + block;
            if (next < (int)n) {
                const int count = next + block <= (int)n ? block : (int)n - next;
                int *theirs = slot_of + (size_t)(half ^ 1) * block;
                int *reads = to_read + (size_t)(half ^ 1) * block;
                ahead.ids = eid + next; ahead.slot_of = theirs; ahead.to_read = reads;
                ahead.reads = expert_block_reserve(m, (int)layer, eid + next, count, theirs, reads);
                glm53_readahead_start(&ahead);
                in_flight = 1;
            }
        } else {
            expert_block_read(m, (int)layer, eid + base, here, mine, to_read);
        }
        for (int i = 0; i < here && !bad; i++) {
            const int j = base + i;
            Slot *slot = &cache->s[mine[i]];
            /* No recency bump here: the reservation already stamped it, and
             * stamping it again now would rank this block above the one
             * being read, making that block the next victims. */
            Mat gate, up, down;
            expert_mats(m, (int)layer, slot, &gate, &up, &down);
            const size_t need = (size_t)nr[j] * D;
            if (need > y_cap) {
                free(y);
                y = malloc(need * sizeof(float));
                y_cap = y ? need : 0;
                if (!y) { bad = 1; break; }
            }
            for (int r = 0; r < nr[j]; r++)
                mlp3(y + (size_t)r * D, in[j] + (size_t)r * D, &gate, &up, &down,
                     c->swiglu_limit, sg, su);
            const uint32_t item[2] = { (uint32_t)eid[j], (uint32_t)nr[j] };
            if (glm53_net_put(fd, item, 2) || glm53_net_io(fd, y, need * sizeof(float), 1))
                bad = 1;
        }
    }
    if (in_flight) glm53_readahead_join(&ahead);   /* never free slots under a reader */
    free(y); free(su); free(sg); free(to_read); free(slot_of);
    for (uint32_t j = 0; in && j < n; j++) free(in[j]);
    free(in); free(nr); free(eid);
    return bad ? -1 : 0;
}

/* What a worker loads: the expert table and cache, nothing else. Returns 0,
 * or 2 when the checkpoint has nothing a worker can serve. Split out of
 * glm53_expert_worker so tests/fuzz_glm53_worker.c can drive
 * glm53_worker_serve_one() without a listening socket. */
static int glm53_worker_open(GModel *m, const char *dir) {
    memset(m, 0, sizeof(*m));
    load_cfg(&m->c, dir);
    st_init(&m->S, dir);
    glm53_mirror_setup(m, dir);
    glm53_pick_prefix(m);
    m->layer_begin = 0;
    m->layer_end = m->c.n_layers;
    if (m->c.first_dense >= m->c.n_layers) {
        fprintf(stderr, "[CLUSTER] this model has no MoE layers to serve\n");
        return 2;
    }
    char first[512];
    snprintf(first, sizeof(first), "%slayers.%d.mlp.experts.0.gate_proj.weight",
             m->prefix, m->c.first_dense);
    st_tensor *probe = st_find(&m->S, first);
    if (!probe || probe->dtype != 3) {
        fprintf(stderr, "[CLUSTER] %s: expert workers serve streamed int4 experts; "
                        "this checkpoint's are resident\n", dir);
        return 2;
    }
    m->streaming = 1;
    expert_geometry(m);
    expert_table_init(m);
    expert_cache_init(m);
    return 0;
}

/* EXPERT_WORKER=1: serve this model's routed experts to a coordinator. Only
 * the expert table and the expert cache are loaded, so all the RAM the dense
 * weights would have taken goes to keeping experts warm. */
static int glm53_expert_worker(const char *dir, int port) {
    static GModel m;
    const int opened = glm53_worker_open(&m, dir);
    if (opened) return opened;

    /* Routing weight: COLI_WORKER_WEIGHT, else this machine's measured disk
     * bandwidth summed over its mirror drives. */
    int weight = 0;
    const char *wenv = getenv("COLI_WORKER_WEIGHT");
    if (wenv && *wenv) weight = atoi(wenv);
    if (weight <= 0)
        for (int r = 0; r < glm53_mirror_nrep; r++) weight += glm53_mirror_probe_weight(&m, r);
    if (weight <= 0) weight = 1;

    /* CLUSTER_WORKER_BIND restricts the listening address (for example a
     * private-network IP); the default is every interface, as in colibri.c. */
    const char *bind_host = getenv("CLUSTER_WORKER_BIND");
    if (bind_host && !*bind_host) bind_host = NULL;
    char service[16];
    snprintf(service, sizeof(service), "%d", port);
    struct addrinfo hint, *found = NULL;
    memset(&hint, 0, sizeof(hint));
    hint.ai_family = bind_host ? AF_UNSPEC : AF_INET;
    hint.ai_socktype = SOCK_STREAM;
    hint.ai_flags = AI_PASSIVE;
    if (getaddrinfo(bind_host, service, &hint, &found) || !found) {
        fprintf(stderr, "[CLUSTER] cannot resolve bind address %s\n", bind_host ? bind_host : "*");
        return 1;
    }
    int listener = socket(found->ai_family, found->ai_socktype, found->ai_protocol);
    int yes = 1;
    if (listener >= 0) setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    if (listener < 0 || bind(listener, found->ai_addr, found->ai_addrlen) || listen(listener, 4)) {
        perror("[CLUSTER] expert worker bind/listen");
        freeaddrinfo(found);
        return 1;
    }
    freeaddrinfo(found);
    fprintf(stderr, "[CLUSTER] GLM-5.3 expert worker listening on %s:%d "
                    "(%d slots/layer, weight %d)\n",
            bind_host ? bind_host : "0.0.0.0", port, m.ecache[m.c.first_dense].cap, weight);
    for (;;) {
        int fd = accept(listener, NULL, NULL);
        if (fd < 0) { if (errno == EINTR) continue; perror("accept"); break; }
        glm53_net_socket_opts(fd);
        int established = 0;
        while (!glm53_worker_serve_one(&m, fd, weight, &established)) {}
        close(fd);
        if (getenv("GLM53_VERBOSE"))
            fprintf(stderr, "[CLUSTER] coordinator left: %ld hits, %ld reads so far\n",
                    m.hits, m.miss);
    }
    close(listener);
    return 0;
}
#else
static int g_glm53_cluster_n = 0;
static void glm53_cluster_init(GModel *m) {
    (void)m;
    if (getenv("CLUSTER_WORKERS") && *getenv("CLUSTER_WORKERS"))
        fprintf(stderr, "[CLUSTER] expert workers are not supported on Windows yet\n");
}
static void glm53_cluster_moe(GModel *m, int layer, const float *x, int tokens,
                              const int *chosen, const float *weight,
                              const int *ids, int n_ids, float *out) {
    (void)m; (void)layer; (void)x; (void)tokens; (void)chosen; (void)weight;
    (void)ids; (void)n_ids; (void)out;
}
static int glm53_expert_worker(const char *dir, int port) {
    (void)dir; (void)port;
    fprintf(stderr, "[CLUSTER] expert workers are not supported on Windows yet\n");
    return 2;
}
#endif

/* Il MoE, in due tempi.
 *
 * Prima si decide: per ogni token del blocco quali esperti servono e con che
 * peso. Poi si legge: l'UNIONE di quegli esperti, in parallelo, perche' una
 * lettura da 14,2 MB e' tempo in cui il disco lavora e la CPU no, e farne una
 * per volta e' stato il collo della prima esecuzione vera (2976 letture in
 * fila). Poi si calcola.
 *
 * Fare l'unione paga due volte: le letture vanno insieme, e un esperto che
 * serve a piu' token del blocco si legge una volta sola. */
/* with_shared 0 (the dense chain, glm53_chain.h): the routed experts only, from out = 0;
 * the device runs the shared expert. */
static void ffn_layer_ex(GModel *m, const GLayer *l, int index, const float *x,
                         int tokens, float *out, int with_shared) {
    const Cfg *c = &m->c;
    const int wide = c->dense_inter > c->moe_inter ? c->dense_inter : c->moe_inter;

    if (index < c->first_dense) {                 /* layer denso: nessun router */
        float *sg = malloc((size_t)tokens * wide * sizeof(float));
        float *su = malloc((size_t)tokens * wide * sizeof(float));
        if (!sg || !su) { fprintf(stderr, "OOM in dense FFN\n"); exit(1); }
        mlp3_rows(out, x, tokens, &l->dg, &l->du, &l->dd, c->swiglu_limit, sg, su);
        free(su); free(sg);
        return;
    }

    const int topk = c->topk;
    double tr = g53p_on() && tokens == 1 ? now_s() : 0;
    (void)tr;
    int *chosen = malloc((size_t)tokens * topk * sizeof(int));
    float *weight = malloc((size_t)tokens * topk * sizeof(float));
    float *scores = malloc((size_t)tokens * c->n_experts * sizeof(float));
    if (!chosen || !weight || !scores) { fprintf(stderr, "OOM in router\n"); exit(1); }

    /* --- primo tempo: il router, per ogni token (every token's logits at once, g53_router_dots;
     * then each token's choice, on its own: the routes recorded after, in token order) --- */
    if (g_g53_pre_scores) memcpy(scores, g_g53_pre_scores, (size_t)tokens * c->n_experts * sizeof(float));
    else g53_router_dots(l->router, c->n_experts, c->hidden, x, tokens, scores);
    #pragma omp parallel for schedule(static) if (tokens > 1)
    for (int t = 0; t < tokens; t++) {
        float *score = scores + (size_t)t * c->n_experts;
        for (int e = 0; e < c->n_experts; e++) score[e] = sigmoidf_(score[e]);
        /* la selezione usa score+bias, il PESO usa lo score puro: la
         * distinzione e' sottile e sbagliarla cambia quali esperti contano
         * quanto. */
        int *mine = chosen + (size_t)t * topk;
        float *mine_w = weight + (size_t)t * topk;
        float total = 0.0f;
        for (int k = 0; k < topk; k++) {
            int best = -1; float value = -INFINITY;
            for (int e = 0; e < c->n_experts; e++) {
                int used = 0;
                for (int j = 0; j < k; j++) if (mine[j] == e) { used = 1; break; }
                float choice = score[e] + (l->rbias ? l->rbias[e] : 0.0f);
                if (!used && choice > value) { value = choice; best = e; }
            }
            /* SEC: all-NaN scores leave best at -1, and score[-1] is the very
             * next read. See rt_router_pick in route_trace.h. */
            mine[k] = rt_router_pick(best, k, c->n_experts, index);
            mine_w[k] = score[mine[k]];
            total += mine_w[k];
        }
        for (int k = 0; k < topk; k++)
            mine_w[k] = mine_w[k] / (total + 1e-20f) * c->routed_scale;
    }
    /* Record the exact experts and post-normalisation gates applied by
     * this layer. The shared helper also bumps .coli_usage counters. */
    for (int t = 0; t < tokens; t++) {
        const int *mine = chosen + (size_t)t * topk;
        const float *mine_w = weight + (size_t)t * topk;
        rt_route(index, t, mine, mine_w, topk);
    }
    rt_trace_end();
    free(scores);

    /* --- secondo e terzo tempo, a blocchi che stanno in cache ---
     *
     * L'unione di un blocco di prefill puo' superare gli slot che il layer
     * possiede: con 13 slot e sette token si arriva a 56 esperti distinti. Se
     * si assegnassero comunque, due esperti finirebbero sullo stesso slot e il
     * secondo sovrascriverebbe il primo mentre il primo e' ancora in uso, il
     * che non da' errore, da' numeri sbagliati. Quindi si lavora a blocchi
     * grandi al piu' quanto la cache: si legge il blocco in parallelo, si
     * applica a tutti i token, si passa al prossimo. */
    /* sg/su/tmp/xg hold a whole block's rows: the shared expert runs on every
     * token, and a routed expert on every token that chose it, batched. */
    float *sg = malloc((size_t)tokens * wide * sizeof(float));
    float *su = malloc((size_t)tokens * wide * sizeof(float));
    float *tmp = malloc((size_t)tokens * c->hidden * sizeof(float));
    float *xg = malloc((size_t)tokens * c->hidden * sizeof(float));
    int *row_t = malloc((size_t)tokens * sizeof(int));
    float *row_w = malloc((size_t)tokens * sizeof(float));
    if (!sg || !su || !tmp || !xg || !row_t || !row_w) { fprintf(stderr, "OOM in MoE\n"); exit(1); }

    /* l'esperto condiviso e' sempre attivo e non passa dalla cache */
    if (with_shared) mlp3_rows(out, x, tokens, &l->rg, &l->ru, &l->rd, c->swiglu_limit, sg, su);
    else memset(out, 0, (size_t)tokens * c->hidden * sizeof(float));

    if (!m->streaming) {
        for (int t = 0; t < tokens; t++)
            for (int k = 0; k < topk; k++) {
                const int eid = chosen[(size_t)t * topk + k];
                mlp3(tmp, x + (size_t)t * c->hidden, &l->eg[eid], &l->eu[eid], &l->ed[eid],
                     c->swiglu_limit, sg, su);
                const float scale = weight[(size_t)t * topk + k];
                float *dst = out + (size_t)t * c->hidden;
                for (int d = 0; d < c->hidden; d++) dst[d] += scale * tmp[d];
            }
        free(row_w); free(row_t); free(xg); free(tmp); free(su); free(sg); free(weight); free(chosen);
        return;
    }

#if defined(COLI_VULKAN) || defined(COLI_CUDA)
    /* CLUSTER_WORKERS wins over the device tier: the routed experts were put on
     * other machines on purpose, and the tier keeps what it already holds. */
    if (XT(ready)() && !g_glm53_cluster_n) {   /* the expert tier: routed experts in rank order after the shared */
        if (tr) G53P_MARK(G53P_ROUTE, tr);
        g53la_wait(index, chosen, tokens == 1 ? topk : 0);   /* the reads into this layer's cache done */
        if (tokens == 1 && g53la_on()) g53la_step(m, index, x, chosen);   /* the next layer's, read while this one computes */
        if (tr) G53P_MARK(G53P_LA, tr);
        ffn_layer_vk(m, index, x, tokens, chosen, weight, out, sg, su, tmp, xg);
        free(row_w); free(row_t); free(xg); free(tmp); free(su); free(sg); free(weight); free(chosen);
        return;
    }
#endif
    /* unione dei distinti, nell'ordine in cui compaiono */
    int *union_ids = malloc((size_t)tokens * topk * sizeof(int));
    int n_union = 0;
    if (!union_ids) { fprintf(stderr, "OOM building expert union\n"); exit(1); }
    for (int i = 0; i < tokens * topk; i++) {
        int seen = 0;
        for (int j = 0; j < n_union; j++) if (union_ids[j] == chosen[i]) { seen = 1; break; }
        if (!seen) union_ids[n_union++] = chosen[i];
    }

    /* With expert workers the routed experts are computed remotely here, and
     * the block loop below finds nothing left to read. Falling through (not
     * returning) keeps a single cleanup path for every buffer of this
     * function. */
    if (g_glm53_cluster_n) {
        for (int i = 0; i < n_union; i++) ehit_mark(m, index, union_ids[i]);
        glm53_cluster_moe(m, index, x, tokens, chosen, weight, union_ids, n_union, out);
        n_union = 0;
    }

    LCache *cache = &m->ecache[index];
    const int block = g53_room(cache);   /* the Vulkan tier's holds stay where they are (#3429) */
    int *slot_of = malloc((size_t)block * sizeof(int));
    int *to_read = malloc((size_t)block * sizeof(int));
    if (!slot_of || !to_read) { fprintf(stderr, "OOM allocating slots\n"); exit(1); }

    for (int base = 0; base < n_union; base += block) {
        const int here = base + block <= n_union ? block : n_union - base;
        expert_block_read(m, index, union_ids + base, here, slot_of, to_read);

        /* Try all experts in this cache-sized block as one Metal command buffer.
         * xg is grouped by expert; rows/rw preserve the exact CPU scatter weights.
         * On any backend refusal/fault, run the original CPU loop unchanged. */
        int metal_done = 0;
#ifdef COLI_METAL
        if (g_metal_ready && !m->gx) {   /* GGUF experts: the CPU's ggml_quants.h only, for now */
            g_metal_moe_attempt++;
            const int max_rows = tokens * topk;
            const void **mg = malloc((size_t)here * sizeof(*mg));
            const void **mu = malloc((size_t)here * sizeof(*mu));
            const void **md = malloc((size_t)here * sizeof(*md));
            const float **mgs = malloc((size_t)here * sizeof(*mgs));
            const float **mus = malloc((size_t)here * sizeof(*mus));
            const float **mds = malloc((size_t)here * sizeof(*mds));
            int *xoff = malloc((size_t)here * sizeof(*xoff));
            int *nr = calloc((size_t)here, sizeof(*nr));
            int *rows = malloc((size_t)max_rows * sizeof(*rows));
            float *rw = malloc((size_t)max_rows * sizeof(*rw));
            float *xg = malloc((size_t)max_rows * c->hidden * sizeof(*xg));
            if (mg && mu && md && mgs && mus && mds && xoff && nr && rows && rw && xg) {
                int R = 0;
                for (int i = 0; i < here; i++) {
                    const int eid = union_ids[base + i];
                    Slot *slot = &cache->s[slot_of[i]];
                    slot->used = ++m->clock;
                    Mat gate, up, down;
                    expert_mats(m, index, slot, &gate, &up, &down);
                    mg[i] = gate.q4; mu[i] = up.q4; md[i] = down.q4;
                    mgs[i] = gate.s; mus[i] = up.s; mds[i] = down.s;
                    xoff[i] = R;
                    for (int t = 0; t < tokens; t++) {
                        float scale = 0.0f;
                        for (int k = 0; k < topk; k++)
                            if (chosen[(size_t)t * topk + k] == eid) {
                                scale = weight[(size_t)t * topk + k];
                                break;
                            }
                        if (scale == 0.0f) continue;
                        memcpy(xg + (size_t)R * c->hidden,
                               x + (size_t)t * c->hidden,
                               (size_t)c->hidden * sizeof(float));
                        rows[R] = t; rw[R] = scale; nr[i]++; R++;
                    }
                }
                metal_done = coli_metal_moe_block_clamped(
                    here, c->hidden, c->moe_inter, 4, 64,
                    mg, mu, md, mgs, mus, mds, xg, xoff, nr, rows, rw,
                    out, tokens, c->swiglu_limit);
                if (metal_done) {
                    g_metal_moe_ok++;
                    g_metal_moe_rows += (uint64_t)R;
                }
            }
            if (!metal_done) g_metal_moe_fallback++;
            free(xg); free(rw); free(rows); free(nr); free(xoff);
            free(mds); free(mus); free(mgs); free(md); free(mu); free(mg);
        }
#endif
        if (!metal_done) {
            /* CPU fallback: one expert at a time, all the tokens that chose it
             * in one batch, then added back in token order. */
            for (int i = 0; i < here; i++) {
                const int eid = union_ids[base + i];
                Slot *slot = &cache->s[slot_of[i]];
                slot->used = ++m->clock;
                Mat gate, up, down;
                expert_mats(m, index, slot, &gate, &up, &down);
                int R = 0;
                for (int t = 0; t < tokens; t++) {
                    float scale = 0.0f;
                    for (int k = 0; k < topk; k++)
                        if (chosen[(size_t)t * topk + k] == eid) {
                            scale = weight[(size_t)t * topk + k];
                            break;
                        }
                    if (scale == 0.0f) continue;
                    memcpy(xg + (size_t)R * c->hidden, x + (size_t)t * c->hidden,
                           (size_t)c->hidden * sizeof(float));
                    row_t[R] = t; row_w[R] = scale; R++;
                }
                if (!R) continue;
                mlp3_rows(tmp, xg, R, &gate, &up, &down, c->swiglu_limit, sg, su);
                for (int r = 0; r < R; r++) {
                    const float *src = tmp + (size_t)r * c->hidden;
                    float *dst = out + (size_t)row_t[r] * c->hidden;
                    const float scale = row_w[r];
                    for (int d = 0; d < c->hidden; d++) dst[d] += scale * src[d];
                }
            }
        }
    }
    free(to_read); free(slot_of); free(union_ids);
    free(row_w); free(row_t); free(xg); free(tmp); free(su); free(sg); free(weight); free(chosen);
}

static void ffn_layer(GModel *m, const GLayer *l, int index, const float *x,
                      int tokens, float *out) {
    ffn_layer_ex(m, l, index, x, tokens, out, 1);
}

/* ---------- caricamento ---------- */
static void vision_load(GModel *m);
static void model_load_range(GModel *m, const char *dir, int b, int e, int io);
static void expert_geometry(GModel *m);
static void expert_table_init(GModel *m);
static void expert_cache_init(GModel *m);

#ifdef COLI_VULKAN
static size_t glm53_mat_dev_bytes(const Mat *w);
/* Upload one matrix as glm53_chain.h's g53c_tensor would (the same format and geometry,
 * so the chain and mv/mm find this copy) and give its host copy back. */
static int g53_dho_drop(Mat *w, int keep, int drop, size_t *bytes) {
    if (keep || !w->resident || !w->vk_name || w->vk_gone || w->rows < 1 || w->columns < 1) return 0;
    const void *p = w->fmt == 0 ? (const void *)w->f : w->fmt == 1 ? (const void *)w->q8 : (const void *)w->q4;
    if (!p || (w->fmt != 0 && w->fmt != 1 && w->fmt != 4) || (w->fmt == 4 && (w->gs < 8 || w->gs % 8))) return 0;
    if (!drop) { *bytes += glm53_mat_dev_bytes(w); return 1; }   /* the decision: what the device will hold */
    if (!(w->fmt == 0 ? coli_vk_tensor_ensure_f32((ColiVkTensor **)&w->vk, w->f, w->columns, w->rows, 0)
                      : coli_vk_tensor_ensure((ColiVkTensor **)&w->vk, p, w->s, w->fmt, w->columns, w->rows,
                                              w->fmt == 4 ? w->gs : 0))) return 0;
    const size_t b = g53_host_bytes(w);
    free((void *)w->f); free((void *)w->q8); free((void *)w->q4); free((void *)w->s);
    w->f = NULL; w->q8 = NULL; w->q4 = NULL; w->s = NULL;
    __atomic_store_n(&w->vk_gone, 1, __ATOMIC_RELEASE);
    coli_vk_dense_host_dropped(b);
    *bytes += b;
    return 1;
}
/* Layer i's resident matrices: its attention (KDA or MLA with its indexer), dense MLP and
 * shared expert. The absorbed kv_b halves stay when the chain will not run every forward:
 * outside it the CPU's attention reads them by row (mm_rows, mv_rows). */
static int g53_dho_layer(GModel *m, int i, int keep_kvb, int drop, size_t *bytes) {
    GLayer *l = &m->layer[i];
    Mat *all[] = {&l->kq, &l->kk, &l->kv, &l->ko, &l->kga, &l->kgb, &l->kfa, &l->kfb, &l->kb,
                  &l->qa, &l->qb, &l->kva, &l->o, &l->iwq, &l->iwk, &l->iwp, &l->ikpg,
                  &l->dg, &l->du, &l->dd, &l->rg, &l->ru, &l->rd};
    int n = 0;
    for (size_t k = 0; k < sizeof(all) / sizeof(all[0]); k++) n += g53_dho_drop(all[k], 0, drop, bytes);
    n += g53_dho_drop(&l->kvb_kt, keep_kvb, drop, bytes);
    n += g53_dho_drop(&l->kvb_v, keep_kvb, drop, bytes);
    return n;
}
/* Every resident matrix but the routed experts: the head (unless tied to the embedding;
 * with tail) and layers [layer_begin, layer_begin + layers). */
static int g53_dho_pass(GModel *m, int keep_kvb, int drop, size_t *bytes, int layers, int tail) {
    int n = tail ? g53_dho_drop(&m->head, 0, drop, bytes) : 0;
    for (int i = m->layer_begin; i < m->layer_begin + layers && i < m->layer_end; i++) n += g53_dho_layer(m, i, keep_kvb, drop, bytes);
    return n;
}
static int g_g53_dho_on, g_g53_dho_keep;
static void g53_dho_finish(GModel *m, int fit_n, int fit_tail, int partial);
/* Once the device is open, before expert_cache_init reads the free memory (g53c_start
 * calls it once the chain's fit is known): the decision (the chain's own, made silently
 * here and printed by g53c_start). With a fit (fit_n >= 0) only the N layers on the device
 * drop their copies, each as g53c_setup places it, and the head only when the whole
 * chain and the head fit (g53_dho_finish); without one, every matrix here, as before. */
static void g53_dho_start(GModel *m, int tier, int fit_n, int fit_tail) {
    if (!g_vk_ready || !m->has_io || m->layer_begin != 0 || m->layer_end != m->c.n_layers) return;
    const int chain = coli_vk_chain_decide(NULL, tier, COLI_VK_CHAIN_UNMEASURED);
    const int keep_kvb = chain != COLI_VK_CHAIN_ON;
    const int L = m->c.n_layers, fitted = fit_n >= 0, n = fitted ? fit_n : L, tail = fitted ? fit_tail : 1;
    size_t bytes = 0;
    g53_dho_pass(m, keep_kvb, 0, &bytes, n, tail);
    if (!coli_vk_dense_host_decide("glm53", fitted ? n > 0 : (chain != COLI_VK_CHAIN_OFF || g_vk_dense), bytes)) return;
    g_g53_dho_model = m;
    g_vk_dense = 1;   /* the steps the chain does not run take the device too: the CPU has no copy */
    g_g53_dho_on = 1; g_g53_dho_keep = keep_kvb;
    if (fitted) { coli_vk_dense_host_layers(n, L); return; }   /* g53c_setup drops each layer it places */
    bytes = 0;
    g53_dho_pass(m, keep_kvb, 1, &bytes, L, 1);
    g53_dho_finish(m, -1, 1, 0);
}
/* g53c_setup placed all of layer i: its host copies go */
static void g53_dho_drop_layer(GModel *m, int i) {
    size_t b = 0;
    if (g_g53_dho_on) g53_dho_layer(m, i, g_g53_dho_keep, 1, &b);
}
/* The head (a full chain with room for it), the line. */
static void g53_dho_finish(GModel *m, int fit_n, int fit_tail, int partial) {
    if (!g_g53_dho_on) return;
    if (fit_n >= 0) {
        size_t b = 0;
        coli_vk_dense_host_layers(fit_n, m->c.n_layers);
        if (fit_tail) g53_dho_drop(&m->head, 0, 1, &b);
    }
    char kept[384];
    snprintf(kept, sizeof kept, "the embedding (and a head tied to it), the routers, the mHC mixes and norms, the vision tower%s%s",
             g_g53_dho_keep ? ", the absorbed kv_b (the chain will not run every forward: the CPU's attention reads it)" : "",
             partial ? ", the head (the chain's tail runs on the CPU)" : "");
    coli_vk_dense_host_placed("glm53", kept);
}
#endif

/* An MLA layer's attention (q_a/q_b, the latent kv_a, kv_b absorbed, o) with its k-pooled indexer: the model's
 * DSA layers and the MTP head's block (layer n_layers) */
static void load_mla(GModel *m, GLayer *l, int i) {
    const Cfg *c = &m->c;
    const char *P = m->prefix;
    const int64_t D = c->hidden, H = c->n_heads, IH = c->index_nh;
    l->qa = load_mat(m, c->q_lora, D, "%slayers.%d.self_attn.q_a_proj.weight", P, i);
    l->qa_ln = load_f32(m, c->q_lora, "%slayers.%d.self_attn.q_a_layernorm.weight", P, i);
    l->qb = load_mat(m, H * c->qk_nope, c->q_lora, "%slayers.%d.self_attn.q_b_proj.weight", P, i);
    l->kva = load_mat(m, c->kv_lora, D, "%slayers.%d.self_attn.kv_a_proj_with_mqa.weight", P, i);
    l->kva_ln = load_f32(m, c->kv_lora, "%slayers.%d.self_attn.kv_a_layernorm.weight", P, i);
    {
        char kvb_name[512];
        snprintf(kvb_name, sizeof(kvb_name),
                 "%slayers.%d.self_attn.kv_b_proj.weight", P, i);
        absorb_kvb(m, l, kvb_name);
    }
    l->o = load_mat(m, D, H * c->v_head, "%slayers.%d.self_attn.o_proj.weight", P, i);
    l->iwq = load_mat(m, IH * c->index_hd, c->q_lora, "%slayers.%d.self_attn.indexer.wq_b.weight", P, i);
    l->iwk = load_mat(m, c->index_hd, D, "%slayers.%d.self_attn.indexer.wk.weight", P, i);
    l->iwp = load_mat(m, IH, D, "%slayers.%d.self_attn.indexer.weights_proj.weight", P, i);
    l->ik_nw = load_f32(m, c->index_hd, "%slayers.%d.self_attn.indexer.k_norm.weight", P, i);
    l->ik_nb = load_f32(m, c->index_hd, "%slayers.%d.self_attn.indexer.k_norm.bias", P, i);
    if (m->c.index_kpool > 1) {
        l->ikpa = load_f32(m, (int64_t)c->index_kpool * c->index_hd,
                           "%slayers.%d.self_attn.indexer.index_kpool_compress_ape", P, i);
        l->ikpg = load_mat(m, c->index_hd, D, "%slayers.%d.self_attn.indexer.index_kpool_compress_gate", P, i);
    }
}
/* a MoE layer's router (its pick bias) and shared expert */
static void load_moe_trunk(GModel *m, GLayer *l, int i) {
    const Cfg *c = &m->c;
    const char *P = m->prefix;
    const int64_t D = c->hidden, shared = (int64_t)c->moe_inter * c->n_shared;
    char probe[256];
    l->router = load_f32(m, c->n_experts * D, "%slayers.%d.mlp.gate.weight", P, i);
    l->rbias = st_find(&m->S, (snprintf(probe, sizeof(probe),
                "%slayers.%d.mlp.gate.e_score_correction_bias", P, i), probe))
               ? load_f32(m, c->n_experts, "%s", probe) : NULL;
    l->rg = load_mat(m, shared, D, "%slayers.%d.mlp.shared_experts.gate_proj.weight", P, i);
    l->ru = load_mat(m, shared, D, "%slayers.%d.mlp.shared_experts.up_proj.weight", P, i);
    l->rd = load_mat(m, D, shared, "%slayers.%d.mlp.shared_experts.down_proj.weight", P, i);
}
/* The MTP head (num_nextn_predict_layers, layer n_layers of the checkpoint or a GGUF's blk.N.nextn.*): its dense
 * matrices loaded now (the CUDA build multiplies them on the card, cu_dense.h), its routed experts the first time a
 * draft picks them, kept on the CPU. GLM53_MTP=0: no drafts. */
static void g53_mtp_load(GModel *m) {
    const Cfg *c = &m->c;
    const char *P = m->prefix, *e = getenv("GLM53_MTP");
    const int L = c->n_layers, D = c->hidden, E = c->n_experts;
    char probe[512];
    memset(&m->mtp, 0, sizeof m->mtp);
    if (c->n_mtp < 1 || E < 1 || c->kv_lora < 1 || (e && *e == '0')) return;
#ifndef COLI_CUDA
    if (!(e && *e == '1')) return;   /* only the CUDA chain's head pays off by default */
#endif
    snprintf(probe, sizeof probe, "%slayers.%d.eh_proj.weight", P, L);
    if (!st_find(&m->S, probe)) {
        fprintf(stderr, "[glm53] the config declares an MTP head and the checkpoint has none (%s): no drafts\n", probe);
        return;
    }
    GLayer *l = &m->mtp.l;
    l->in_ln = load_f32(m, D, "%slayers.%d.input_layernorm.weight", P, L);
    l->post_ln = load_f32(m, D, "%slayers.%d.post_attention_layernorm.weight", P, L);
    load_mla(m, l, L);
    load_moe_trunk(m, l, L);
    l->eg = calloc((size_t)E, sizeof(Mat)); l->eu = calloc((size_t)E, sizeof(Mat)); l->ed = calloc((size_t)E, sizeof(Mat));
    m->mtp.loaded = calloc((size_t)E, 1);
    if (!l->eg || !l->eu || !l->ed || !m->mtp.loaded) { fprintf(stderr, "OOM loading the MTP head\n"); exit(1); }
    m->mtp.eh = load_mat(m, D, 2 * (int64_t)D, "%slayers.%d.eh_proj.weight", P, L);
    m->mtp.enorm = load_f32(m, D, "%slayers.%d.enorm.weight", P, L);
    m->mtp.hnorm = load_f32(m, D, "%slayers.%d.hnorm.weight", P, L);
    m->mtp.norm = load_f32(m, D, "%slayers.%d.shared_head.norm.weight", P, L);
    m->mtp.swap = getenv("GLM53_MTP_SWAP") && atoi(getenv("GLM53_MTP_SWAP"));
    m->mtp.prenorm = getenv("GLM53_MTP_PRENORM") && atoi(getenv("GLM53_MTP_PRENORM"));
    m->mtp.cpu_ok = e && *e == '1';
    { const char *p2 = getenv("GLM53_MTP_P2"); m->mtp.p2 = p2 && *p2 ? (float)atof(p2) : 0.95f; }
    m->mtp.on = 1;
    fprintf(stderr, "[glm53] MTP head: layer %d drafts a token a decode step on the CUDA chain, verified with it "
                    "(GLM53_MTP=0: none, 1: on the CPU too)\n", L);
}

static void model_load_range(GModel *m, const char *dir, int layer_begin,
                             int layer_end, int load_io) {
    load_cfg(&m->c, dir);
    st_init(&m->S, dir);
    glm53_mirror_setup(m, dir);
    glm53_pick_prefix(m);
    const char *P = m->prefix;
    /* Le misure con cui il forward legge i vettori f32 (vedi load_f32) e le
     * forme delle matrici (vedi load_mat). Le matrici mHC sono
     * [(2+hc)*hc, hc*hidden], come in hyper_connections.h. */
    const Cfg *c = &m->c;
    const int64_t D = c->hidden, hc = c->hc_mult, hc_mix = (2 + hc) * hc;
    char probe[256];

    if (layer_end < 0 || layer_end > m->c.n_layers) layer_end = m->c.n_layers;
    if (layer_begin < 0) layer_begin = 0;
    if (layer_begin > layer_end) layer_begin = layer_end;
    m->layer_begin = layer_begin;
    m->layer_end = layer_end;
    m->has_io = load_io;

    if (load_io) {
        m->embed = load_f32(m, c->vocab * D, "%sembed_tokens.weight", P);
        m->final_norm = load_f32(m, D, "%snorm.weight", P);
    }
    /* La testa e' l'unica matrice grande fuori dagli esperti: a vocab 154880
     * per hidden 4096 sono 2,5 GB in f32, quindi passa dallo stesso
     * quantizzatore dei densi. Se il checkpoint la lega all'embedding, si
     * riusa quella tabella cosi' com'e'. Un segment che non tiene l'ultimo
     * layer non la carica proprio: non ha logit da produrre. */
    if (load_io) {
        if (st_find(&m->S, "lm_head.weight")) {
            m->head = load_mat(m, c->vocab, D, "lm_head.weight");
        } else {
            memset(&m->head, 0, sizeof(m->head));
            m->head.f = m->embed;
            m->head.rows = m->c.vocab;
            m->head.columns = m->c.hidden;
        }
    }
    m->layer = calloc((size_t)m->c.n_layers, sizeof(*m->layer));

    /* Streaming o residenti: lo decide il contenitore, non una variabile
     * d'ambiente. Si guarda il primo esperto del primo layer sparso. */
    int probe_layer = m->c.first_dense > layer_begin ? m->c.first_dense : layer_begin;
    if (probe_layer < layer_end) {
        char first[512];
        snprintf(first, sizeof(first), "%slayers.%d.mlp.experts.0.gate_proj.weight",
                 P, probe_layer);
        st_tensor *probe_expert = st_find(&m->S, first);
        if (!probe_expert) { fprintf(stderr, "missing %s\n", first); exit(1); }
        m->gx = st_is_ggml(probe_expert->dtype);   /* a GGUF's quantized experts stream too */
        m->streaming = probe_expert->dtype == 3 || m->gx;
    }
    if (m->streaming) {
        expert_geometry(m);
        expert_table_init(m);
    }

    for (int i = layer_begin; i < layer_end; i++) {
        GLayer *l = &m->layer[i];
        l->in_ln = load_f32(m, D, "%slayers.%d.input_layernorm.weight", P, i);
        l->post_ln = load_f32(m, D, "%slayers.%d.post_attention_layernorm.weight", P, i);
        l->hc_attn_fn = load_f32(m, hc_mix * hc * D, "%slayers.%d.hc_attn_fn", P, i);
        l->hc_attn_base = load_f32(m, hc_mix, "%slayers.%d.hc_attn_base", P, i);
        l->hc_attn_scale = load_f32(m, 3, "%slayers.%d.hc_attn_scale", P, i);
        l->hc_ffn_fn = load_f32(m, hc_mix * hc * D, "%slayers.%d.hc_ffn_fn", P, i);
        l->hc_ffn_base = load_f32(m, hc_mix, "%slayers.%d.hc_ffn_base", P, i);
        l->hc_ffn_scale = load_f32(m, 3, "%slayers.%d.hc_ffn_scale", P, i);
        if (m->c.is_full[i]) {
            load_mla(m, l, i);
        } else {
            l->kq = load_mat(m, c->kda_proj, D, "%slayers.%d.self_attn.q_proj.weight", P, i);
            l->kk = load_mat(m, c->kda_proj, D, "%slayers.%d.self_attn.k_proj.weight", P, i);
            l->kv = load_mat(m, c->kda_proj, D, "%slayers.%d.self_attn.v_proj.weight", P, i);
            l->ko = load_mat(m, D, c->kda_proj, "%slayers.%d.self_attn.o_proj.weight", P, i);
            l->kga = load_mat(m, c->kda_hd, D, "%slayers.%d.self_attn.g_a_proj.weight", P, i);
            l->kgb = load_mat(m, c->kda_proj, c->kda_hd, "%slayers.%d.self_attn.g_b_proj.weight", P, i);
            l->kfa = load_mat(m, c->kda_hd, D, "%slayers.%d.self_attn.f_a_proj.weight", P, i);
            l->kfb = load_mat(m, c->kda_proj, c->kda_hd, "%slayers.%d.self_attn.f_b_proj.weight", P, i);
            l->kb = load_mat(m, c->kda_heads, D, "%slayers.%d.self_attn.b_proj.weight", P, i);
            l->dt = load_f32(m, c->kda_proj, "%slayers.%d.self_attn.dt_bias", P, i);
            {   /* exp(A_log), the decay rate: llama.cpp writes it negated (ssm_a = -exp(A_log)) */
                float *aexp = malloc((size_t)c->kda_heads * sizeof(float));
                if (!aexp) { fprintf(stderr, "OOM\n"); exit(1); }
                if (st_find(&m->S, (snprintf(probe, sizeof(probe), "%slayers.%d.self_attn.ssm_a", P, i), probe))) {
                    const float *neg = load_f32(m, c->kda_heads, "%s", probe);
                    float *alog = malloc((size_t)c->kda_heads * sizeof(float));
                    if (!alog) { fprintf(stderr, "OOM\n"); exit(1); }
                    for (int h = 0; h < c->kda_heads; h++) { aexp[h] = -neg[h]; alog[h] = logf(-neg[h]); }
                    free((void *)neg);
                    l->alog = alog;   /* the Vulkan chain's input, which takes exp of it */
                } else {
                    l->alog = load_f32(m, c->kda_heads, "%slayers.%d.self_attn.A_log", P, i);
                    for (int h = 0; h < c->kda_heads; h++) aexp[h] = expf(l->alog[h]);
                }
                l->aexp = aexp;
            }
            l->onorm = load_f32(m, c->kda_hd, "%slayers.%d.self_attn.o_norm.weight", P, i);
            /* Il checkpoint tiene q/k/v conv separate; la ricorrenza le vuole
             * concatenate nello stesso ordine di qkv. */
            {
                int width = m->c.kda_proj * m->c.conv_k;
                float *conv = malloc((size_t)3 * width * sizeof(float));
                const char *parts[3] = { "q_conv1d", "k_conv1d", "v_conv1d" };
                for (int p = 0; p < 3; p++) {
                    const float *piece = load_f32(m, width, "%slayers.%d.self_attn.%s.weight",
                                                  P, i, parts[p]);
                    memcpy(conv + (size_t)p * width, piece, (size_t)width * sizeof(float));
                    free((void *)piece);
                }
                l->conv = conv;
            }
        }
        if (i < m->c.first_dense) {
            l->dg = load_mat(m, c->dense_inter, D, "%slayers.%d.mlp.gate_proj.weight", P, i);
            l->du = load_mat(m, c->dense_inter, D, "%slayers.%d.mlp.up_proj.weight", P, i);
            l->dd = load_mat(m, D, c->dense_inter, "%slayers.%d.mlp.down_proj.weight", P, i);
        } else {
            load_moe_trunk(m, l, i);
            /* Gli esperti quantizzati restano su disco: sono il 97% dei byte
             * e nessuna macchina li tiene in RAM. Un checkpoint f32, come le
             * fixture degli oracoli, e' piccolo e si carica tutto. */
            if (!m->streaming) {
                l->eg = malloc((size_t)m->c.n_experts * sizeof(Mat));
                l->eu = malloc((size_t)m->c.n_experts * sizeof(Mat));
                l->ed = malloc((size_t)m->c.n_experts * sizeof(Mat));
                for (int e = 0; e < m->c.n_experts; e++) {
                    l->eg[e] = load_mat(m, c->moe_inter, D, "%slayers.%d.mlp.experts.%d.gate_proj.weight", P, i, e);
                    l->eu[e] = load_mat(m, c->moe_inter, D, "%slayers.%d.mlp.experts.%d.up_proj.weight", P, i, e);
                    l->ed[e] = load_mat(m, D, c->moe_inter, "%slayers.%d.mlp.experts.%d.down_proj.weight", P, i, e);
                }
            }
        }
    }
    if (load_io && layer_begin == 0 && layer_end == m->c.n_layers) g53_mtp_load(m);
    vision_load(m);
#ifdef COLI_METAL
    /* Metal is runtime opt-in. Failure is non-fatal: the existing CPU path
     * remains authoritative and streamed routed experts are deliberately
     * excluded from this first integration step. */
    if (getenv("COLI_METAL") && atoi(getenv("COLI_METAL"))) {
        g_metal_ready = coli_metal_init() && coli_metal_available();
        fprintf(stderr, g_metal_ready
                ? "Metal: active for resident matrices\n"
                : "Metal: no usable device, falling back to CPU\n");
    }
#endif
#ifdef COLI_VULKAN
    /* Il device si apre dopo i pesi: se non c'e', il motore continua sulla CPU
     * senza dire niente di piu' di una riga, perche' Vulkan qui e' un'opzione
     * e non un requisito. */
    if (getenv("COLI_VULKAN") && atoi(getenv("COLI_VULKAN"))) {
        /* The backend finds qmatmul.spv and its siblings (COLI_VK_SHADERS, the file or
         * its directory; else shaders/ next to the binary, then in the working
         * directory). The routed experts of a streaming container go to the shared
         * expert tier (glm53_vk_tier_start, once the history is read); while it will
         * be tried, a device that shares the CPU's RAM keeps the resident matrices on
         * the CPU (coli_vk_dense_decide, COLI_VK_DENSE overrides). */
        const int tier = vkt_wanted() && m->streaming && m->c.n_experts > 0 && m->c.swiglu_limit > 0.f;
        g_vk_ready = coli_vk_init_env_tier("glm53", tier);
        g_vk_dense = g_vk_ready && coli_vk_dense();
        if (g_vk_ready) coli_vk_set_swiglu_limit(m->c.swiglu_limit);
        if (!g_vk_ready) fprintf(stderr, "Vulkan: no usable device, falling back to CPU\n");
        else if (g_vk_dense) fprintf(stderr, "Vulkan: active for resident matrices\n");
        /* COLI_VK_CHAIN: decided, fitted (how many layers the device holds) and placed, with
         * COLI_VK_DENSE_HOST's host copies of those layers given back, before the expert cache
         * sizes itself from the free memory and before the tier */
        g53c_start(m);
    } else coli_vk_say_unused("glm53");   /* #2289 */
#endif
    /* La cache si dimensiona qui, non prima: quanto si puo' spendere dipende
     * da quanto hanno gia' preso i pesi, e prima del ciclo sui layer non
     * l'avevano ancora preso. */
    if (m->streaming) expert_cache_init(m);
    glm53_cluster_init(m);                /* CLUSTER_WORKERS: experts on other machines */
}

/* ---------- vision ----------
 * La torre e' in vision_tower.h e non sa nulla di GLM: qui si riempiono solo i
 * puntatori ai pesi e si traduce la config. Il checkpoint solo-testo non porta
 * `model.visual.*` e allora has_vision resta 0: l'engine funziona identico. */
static void vision_load(GModel *m) {
    const Cfg *c = &m->c;
    m->has_vision = 0;
    if (c->vis_layers <= 0) return;
    if (!st_find(&m->S, "model.visual.patch_embed.proj.weight")) {
        /* La config annuncia una torre che il checkpoint non porta: si serve
         * solo testo, e lo si dice qui e al gateway (CAPS vision=0), invece di
         * lasciarlo scoprire a chi manda una foto. */
        fprintf(stderr, "vision_config present but model.visual.* tensors absent: "
                        "serving text only, images will be refused\n");
        return;
    }
    const char *V = "model.visual.";

    m->vision.config = (ColiVisionConfig){
        .depth = c->vis_layers, .hidden = c->vis_hidden, .heads = c->vis_heads,
        .head_dim = c->vis_hidden / c->vis_heads, .intermediate = c->vis_inter,
        .patch = c->vis_patch, .temporal = c->vis_temporal, .merge = c->vis_merge,
        .in_channels = c->vis_in_ch, .out_hidden = c->vis_out_hidden,
        .proj_intermediate = c->vis_proj_inter ? c->vis_proj_inter : c->vis_inter,
        .eps = c->vis_eps, .swiglu_limit = c->vis_swiglu_limit,
        .rope_theta = 10000.0f,
    };
    /* Le forme sono quelle scritte accanto ai campi in vision_tower.h. */
    const ColiVisionConfig *vc = &m->vision.config;
    const int64_t hidden = vc->hidden, inter = vc->intermediate, out = vc->out_hidden;
    const int64_t proj = vc->proj_intermediate, merge = vc->merge;
    const int64_t patch = (int64_t)vc->in_channels * vc->temporal * vc->patch * vc->patch;
    m->vision.patch_w = load_f32(m, hidden * patch, "%spatch_embed.proj.weight", V);
    m->vision.patch_b = load_f32(m, hidden, "%spatch_embed.proj.bias", V);
    m->vision.post_norm = load_f32(m, hidden, "%spost_layernorm.weight", V);
    m->vision.down_w = load_f32(m, out * hidden * merge * merge, "%sdownsample.weight", V);
    m->vision.down_b = load_f32(m, out, "%sdownsample.bias", V);
    m->vision.merger_proj = load_f32(m, out * out, "%smerger.proj.weight", V);
    m->vision.merger_norm_w = load_f32(m, out, "%smerger.post_projection_norm.weight", V);
    m->vision.merger_norm_b = load_f32(m, out, "%smerger.post_projection_norm.bias", V);
    m->vision.merger_gate = load_f32(m, proj * out, "%smerger.gate_proj.weight", V);
    m->vision.merger_up = load_f32(m, proj * out, "%smerger.up_proj.weight", V);
    m->vision.merger_down = load_f32(m, out * proj, "%smerger.down_proj.weight", V);

    m->vblocks = calloc((size_t)c->vis_layers, sizeof(*m->vblocks));
    if (!m->vblocks) { fprintf(stderr, "OOM allocating vision blocks\n"); exit(1); }
    for (int b = 0; b < c->vis_layers; b++) {
        ColiVisionBlock *vb = &m->vblocks[b];
        vb->norm1 = load_f32(m, hidden, "%sblocks.%d.norm1.weight", V, b);
        vb->norm2 = load_f32(m, hidden, "%sblocks.%d.norm2.weight", V, b);
        vb->qkv_w = load_f32(m, 3 * hidden * hidden, "%sblocks.%d.attn.qkv.weight", V, b);
        vb->qkv_b = load_f32(m, 3 * hidden, "%sblocks.%d.attn.qkv.bias", V, b);
        vb->q_norm = load_f32(m, vc->head_dim, "%sblocks.%d.attn.q_norm.weight", V, b);
        vb->k_norm = load_f32(m, vc->head_dim, "%sblocks.%d.attn.k_norm.weight", V, b);
        vb->proj_w = load_f32(m, hidden * hidden, "%sblocks.%d.attn.proj.weight", V, b);
        vb->proj_b = load_f32(m, hidden, "%sblocks.%d.attn.proj.bias", V, b);
        vb->gate_w = load_f32(m, inter * hidden, "%sblocks.%d.mlp.gate_proj.weight", V, b);
        vb->gate_b = load_f32(m, inter, "%sblocks.%d.mlp.gate_proj.bias", V, b);
        vb->up_w = load_f32(m, inter * hidden, "%sblocks.%d.mlp.up_proj.weight", V, b);
        vb->up_b = load_f32(m, inter, "%sblocks.%d.mlp.up_proj.bias", V, b);
        vb->down_w = load_f32(m, hidden * inter, "%sblocks.%d.mlp.down_proj.weight", V, b);
        vb->down_b = load_f32(m, hidden, "%sblocks.%d.mlp.down_proj.bias", V, b);
    }
    m->vision.blocks = m->vblocks;
    m->has_vision = 1;
}

/* Un'immagine gia' in patch -> embedding pronti per il flusso testuale.
 *
 * `patches` e' [grid_h*grid_w, in_channels*temporal*patch*patch] nell'ordine in
 * cui il processore li produce; la torre restituisce
 * grid_h/merge * grid_w/merge righe da out_hidden. Il chiamante possiede il
 * buffer restituito. */
static float *vision_encode(GModel *m, const float *patches,
                            int grid_h, int grid_w, int *out_tokens) {
    if (!m->has_vision) {
        fprintf(stderr, "this checkpoint does not include the vision tower\n");
        exit(1);
    }
    const int tokens = coli_vision_output_tokens(&m->vision.config, grid_h, grid_w);
    if (tokens <= 0) {
        fprintf(stderr, "grid %dx%d is not divisible by merge size %d\n",
                grid_h, grid_w, m->vision.config.merge);
        exit(1);
    }
    float *out = malloc((size_t)tokens * m->vision.config.out_hidden * sizeof(float));
    if (!out) { fprintf(stderr, "OOM allocating vision embeddings\n"); exit(1); }
    if (coli_vision_forward(out, &m->vision, patches, grid_h, grid_w) != 0) {
        fprintf(stderr, "vision tower rejected the input\n");
        exit(1);
    }
    /* La torre esce a out_hidden; il flusso testuale vuole hidden. Il
     * checkpoint li dichiara uguali (4096) e il merger e' proprio il pezzo che
     * fa combaciare i due, quindi una differenza qui e' una config sbagliata,
     * non qualcosa da rattoppare in silenzio. */
    if (m->vision.config.out_hidden != m->c.hidden) {
        fprintf(stderr, "vision out_hidden %d != hidden %d\n",
                m->vision.config.out_hidden, m->c.hidden);
        exit(1);
    }
    *out_tokens = tokens;
    return out;
}

/* ---------- sessione ---------- */
static GSession *session_open(const GModel *m, int cap) {
    const Cfg *c = &m->c;
    GSession *s = calloc(1, sizeof(*s));
    if (!s) { fprintf(stderr, "OOM allocating session\n"); exit(1); }
    s->cap = cap;
    s->layer = calloc((size_t)c->n_layers, sizeof(*s->layer));
    if (!s->layer) { fprintf(stderr, "OOM allocating layer states\n"); exit(1); }
    if (c->kda_proj)
        s->kda_scratch = malloc((size_t)coli_kda_scratch_floats(c->kda_heads, c->kda_hd,
                                                                c->kda_hd) * sizeof(float));
    for (int i = 0; i < c->n_layers; i++) {
        GLayerState *st = &s->layer[i];
        if (c->is_full[i]) {
            st->latent = malloc((size_t)cap * c->kv_lora * sizeof(float));
            st->ikeys = malloc((size_t)cap * c->index_hd * sizeof(float));
            st->igates = malloc((size_t)cap * c->index_hd * sizeof(float));
            if (!st->latent || !st->ikeys || !st->igates) {
                fprintf(stderr, "OOM allocating cache for layer %d\n", i); exit(1);
            }
        } else if (c->kda_proj) {
            st->kda_state = calloc((size_t)c->kda_heads * c->kda_hd * c->kda_hd,
                                   sizeof(float));
            st->kda_window = calloc((size_t)3 * c->kda_proj * c->conv_k, sizeof(float));
            if (!st->kda_state || !st->kda_window) {
                fprintf(stderr, "OOM allocating KDA state for layer %d\n", i); exit(1);
            }
        }
    }
    if (getenv("GLM53_VERBOSE")) {
        int full = 0;
        for (int i = 0; i < c->n_layers; i++) if (c->is_full[i]) full++;
        const double per_token = (double)full * (c->kv_lora + 2 * c->index_hd) * sizeof(float);
        fprintf(stderr, "cache: %.1f KB per token across %d DSA layers "
                        "(%.2f GB at %d positions)\n",
                per_token / 1024.0, full, per_token * cap / 1e9, cap);
    }
    return s;
}

static void session_close(const GModel *m, GSession *s) {
    if (!s) return;
#ifdef COLI_CUDA
    g53u_session_gone(s);   /* the CUDA chain's copy of its state goes with it */
#endif
#ifdef COLI_VULKAN
    g53c_session_gone(s);   /* the dense chain's copy of its state goes with it */
#endif
    for (int i = 0; i < m->c.n_layers; i++) {
        GLayerState *st = &s->layer[i];
        free(st->latent); free(st->ikeys); free(st->igates);
        free(st->kda_state); free(st->kda_window);
        for (int r = 0; r < 2; r++) if (s->kst[r]) { free(s->kst[r][i]); free(s->kwin[r][i]); }
    }
    for (int r = 0; r < 2; r++) { free(s->kst[r]); free(s->kwin[r]); }
    free(s->mtp.latent); free(s->mtp.ikeys); free(s->mtp.igates); free(s->hrow);
    free(s->kda_scratch);
    free(s->layer);
    free(s);
}

/* I layer [begin, end) su `streams`, che entra e esce come H flussi residui
 * per posizione. E' il pezzo che un segment esegue: prima e dopo ci sono
 * l'embedding e la testa, che stanno agli estremi della catena e non in mezzo.
 *
 * `next` e' il secondo banco, della stessa misura: il passaggio li scambia a
 * ogni sito, quindi alla fine il risultato puo' essere in uno o nell'altro, e
 * la funzione restituisce quale. */
#ifdef COLI_VULKAN
static int g53c_forward(GModel *m, GSession *s, float *streams, int n, int start);
static void g53c_cpu_step(const GModel *m, const GSession *s, int start);
static int g_vk_chain;
#endif
#ifdef COLI_CUDA
static int g53u_forward(GModel *m, GSession *s, float *streams, int n, int start);
static void g53u_cpu_step(const GModel *m, const GSession *s, int start);
#endif
/* la ricorrenza KDA di uno scatto: stato e finestra di ogni strato lineare */
typedef struct { float **state, **window; int n_layers; } Glm53PinState;
static int glm53_state_capture(const GModel *m, Glm53PinState **into, const GSession *s);
static void glm53_state_restore(const GModel *m, const Glm53PinState *st, GSession *s);

/* Fermare un prefill fra un layer e l'altro, non solo fra un pezzo e l'altro.
 *
 * Un pezzo di prefill su CPU e' lungo, e un CANCEL che arriva a inizio pezzo
 * aspettava tutto il pezzo. Rimpicciolire i pezzi costa a ogni prefill: gli
 * esperti si rileggono una volta per pezzo e per layer (misure in #1748).
 * Guardare fra i layer costa una select per layer e basta.
 *
 * Un pezzo fermato a meta' ha fatto avanzare solo i layer prima del punto:
 * forward_prefill lo butta, rimettendo lo stato KDA com'era all'inizio del
 * pezzo. Le righe DSA dei layer gia' passati sono posizionali e il pezzo dopo
 * le riscrive. Impostato solo da forward_prefill, per la durata di un pezzo:
 * la decodifica e gli altri chiamanti di run_layers non lo vedono mai. */
static int (*g_layer_halt)(void *) = NULL;
static void *g_layer_halt_arg = NULL;
static int g_halted_at_layer = -1;
static int g_halted_on_device = 0;   /* il layer l'ha fermato la catena Vulkan */

static float *run_layers(GModel *m, GSession *s, float *streams, float *next,
                         int n, int start, int begin, int end) {
    const Cfg *c = &m->c;
    const int H = c->hc_mult, D = c->hidden;
    const int from = begin;   /* g_layer_halt: anche dopo i layer di una catena parziale */
#ifdef COLI_VULKAN
    /* every layer on the device (glm53_chain.h); 0: the CPU below, its state current
     * first; a partial chain (the first N layers on the device) hands the streams back
     * after layer N - 1 and the CPU runs the rest from there; -1: g_layer_halt stopped
     * it between layers */
    if (g_vk_chain && begin == 0 && end == c->n_layers) {
        const int done = g53c_forward(m, s, streams, n, start);
        if (done < 0) return NULL;   /* i due banchi restano al chiamante */
        if (done >= c->n_layers) return streams;
        if (!done) g53c_cpu_step(m, s, start);
        begin = done;
    }
#endif
#ifdef COLI_CUDA
    /* every layer on the CUDA chain (glm53_cuchain.h); 0: the CPU below, its state current first;
     * -1: g_layer_halt stopped it between layers */
    if (begin == 0 && end == c->n_layers && g53u_wanted(m)) {
        const int done = g53u_forward(m, s, streams, n, start);
        if (done < 0) return NULL;
        if (done >= c->n_layers) return streams;
        if (!done) g53u_cpu_step(m, s, start);
    }
#endif
    float *collapsed = malloc((size_t)n * D * sizeof(float));
    float *normed = malloc((size_t)n * D * sizeof(float));
    float *branch = malloc((size_t)n * D * sizeof(float));
    float *post = malloc((size_t)n * H * sizeof(float));
    float *comb = malloc((size_t)n * H * H * sizeof(float));
    if (!collapsed || !normed || !branch || !post || !comb) {
        fprintf(stderr, "OOM allocating forward-pass temporaries\n"); exit(1);
    }
    /* an MTP verify's rows on the CPU (g53_mtp_verify, 2 or 3): each KDA layer a row at a time, its state and window after
     * each row but the last kept in kst[r] / kwin[r] for g53_mtp_rollback */
    const int keep = s->keep == start + 1 && (n == 2 || n == 3) && begin == 0 && end == c->n_layers;
    s->keep_cpu = 0;
    for (int r = 0; keep && r + 1 < n; r++)
        if (!s->kst[r] && (!(s->kst[r] = calloc((size_t)c->n_layers, sizeof(float *))) ||
                           !(s->kwin[r] = calloc((size_t)c->n_layers, sizeof(float *))))) {
            fprintf(stderr, "OOM allocating the verify's KDA copies\n"); exit(1);
        }

    for (int i = begin; i < end; i++) {
        if (g_layer_halt && i > from && g_layer_halt(g_layer_halt_arg)) {
            g_halted_at_layer = i;
            g_halted_on_device = 0;
            free(comb); free(post); free(branch); free(normed); free(collapsed);
            return NULL;          /* i due banchi restano al chiamante */
        }
        GLayer *l = &m->layer[i];
        for (int site = 0; site < 2; site++) {
            const float *fn = site ? l->hc_ffn_fn : l->hc_attn_fn;
            const float *base = site ? l->hc_ffn_base : l->hc_attn_base;
            const float *scale = site ? l->hc_ffn_scale : l->hc_attn_scale;
            for (int t = 0; t < n; t++)
                coli_hc_pre(collapsed + (size_t)t * D, post + (size_t)t * H,
                            comb + (size_t)t * H * H, streams + (size_t)t * H * D,
                            fn, scale, base, H, D, c->hc_iters, c->eps, c->hc_eps);
            for (int t = 0; t < n; t++)
                rms(normed + (size_t)t * D, collapsed + (size_t)t * D,
                    site ? l->post_ln : l->in_ln, D, c->eps);
            const double t_phase = now_s();
            if (!site) {
                GLayerState *st = &s->layer[i];
                /* Lo stato non si azzera a ogni chiamata: e' della
                 * conversazione, e azzerarlo qui vorrebbe dire ricominciare
                 * la ricorrenza a ogni token generato. */
                if (c->is_full[i]) mla_layer(c, l, normed, n, branch, st, start);
                else if (keep) {
                    const size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd, nw = (size_t)3 * c->kda_proj * c->conv_k;
                    for (int r = 0; r < n; r++) {
                        kda_layer(c, l, normed + (size_t)r * D, 1, branch + (size_t)r * D, st->kda_state, st->kda_window, s->kda_scratch);
                        if (r + 1 == n) break;
                        if (!s->kst[r][i] && (!(s->kst[r][i] = malloc(ns * sizeof(float))) || !(s->kwin[r][i] = malloc(nw * sizeof(float))))) {
                            fprintf(stderr, "OOM allocating the verify's KDA copies\n"); exit(1);
                        }
                        memcpy(s->kst[r][i], st->kda_state, ns * sizeof(float));
                        memcpy(s->kwin[r][i], st->kda_window, nw * sizeof(float));
                    }
                }
                else kda_layer(c, l, normed, n, branch, st->kda_state, st->kda_window,
                               s->kda_scratch);
            } else {
                ffn_layer(m, l, i, normed, n, branch);
            }
            /* Un solo paio di letture del clock per sito, il ramo dice a chi
             * va il tempo. */
            *(site ? &m->t_ffn : &m->t_attn) += now_s() - t_phase;
            for (int t = 0; t < n; t++)
                coli_hc_post(next + (size_t)t * H * D, branch + (size_t)t * D,
                             streams + (size_t)t * H * D, post + (size_t)t * H,
                             comb + (size_t)t * H * H, H, D);
            float *swap = streams; streams = next; next = swap;
        }
    }
    free(comb); free(post); free(branch); free(normed); free(collapsed);
    s->keep_cpu = keep ? n : 0;
    return streams;
}
#ifdef COLI_VULKAN
#include "coli_kv_plan.h"   /* the KV cache for the whole context at once (COLI_KV_PLAN) */
static int g53_slot_ctx_env(void);   /* below: a serve slot's context */
#include "glm53_chain.h"   /* COLI_VK_CHAIN: every layer's dense chain on the device */
#endif
#ifdef COLI_CUDA
#include "glm53_cuchain.h"   /* COLI_CUDA_CHAIN: every layer on the CUDA chain, the experts on the CUDA tier */
#endif

/* Rilascio completo del modello.
 *
 * Una CLI che finisce lascia fare al sistema operativo; un ospite che tiene
 * piu' motori nello stesso processo no, e un motore che non si smonta diventa
 * una perdita per richiesta. Ogni allocazione fatta dal caricamento ha qui il
 * suo rilascio, l'indice dei tensori compreso. */
static void mat_release(Mat *mat) {
    free(mat->vk_name);
#ifdef COLI_METAL
    if (mat->metal) coli_metal_tensor_free((ColiMetalTensor *)mat->metal);
#endif
#ifdef COLI_VULKAN
    if (mat->vk) coli_vk_tensor_free((ColiVkTensor *)mat->vk);
#endif
    free((void *)mat->f); free((void *)mat->q8);
    free((void *)mat->q4); free((void *)mat->s);
    memset(mat, 0, sizeof(*mat));
}

static void model_release(GModel *m) {
    if (!m) return;
    if (m->layer) {
        for (int i = m->layer_begin; i < m->layer_end; i++) {
            GLayer *l = &m->layer[i];
            Mat *mats[] = { &l->kq, &l->kk, &l->kv, &l->ko, &l->kga, &l->kgb,
                            &l->kfa, &l->kfb, &l->kb, &l->qa, &l->qb, &l->kva,
                            &l->kvb_kt, &l->kvb_v, &l->o, &l->iwq, &l->iwk,
                            &l->iwp, &l->ikpg, &l->dg, &l->du, &l->dd,
                            &l->rg, &l->ru, &l->rd };
            for (size_t k = 0; k < sizeof(mats) / sizeof(*mats); k++) mat_release(mats[k]);
            const float *vectors[] = { l->in_ln, l->post_ln, l->hc_attn_fn,
                                       l->hc_attn_base, l->hc_attn_scale,
                                       l->hc_ffn_fn, l->hc_ffn_base, l->hc_ffn_scale,
                                       l->conv, l->dt, l->alog, l->onorm,
                                       l->qa_ln, l->kva_ln, l->ik_nw, l->ik_nb,
                                       l->ikpa, l->router, l->rbias };
            for (size_t k = 0; k < sizeof(vectors) / sizeof(*vectors); k++)
                free((void *)vectors[k]);
            if (!m->streaming && l->eg) {
                for (int e = 0; e < m->c.n_experts; e++) {
                    mat_release(&l->eg[e]); mat_release(&l->eu[e]); mat_release(&l->ed[e]);
                }
            }
            free(l->eg); free(l->eu); free(l->ed);
        }
        free(m->layer);
    }
    if (m->ecache) {
        for (int i = 0; i < m->c.n_layers; i++) {
            LCache *cache = &m->ecache[i];
            for (int j = 0; j < cache->cap; j++) g53_slot_free(&cache->s[j]);
            free(cache->s);
        }
        free(m->ecache);
    }
    if (m->ehit) {
        for (int i = 0; i < m->c.n_layers; i++) free(m->ehit[i]);
        free(m->ehit);
    }
    free(m->eref);
    if (m->vblocks) {
        for (int b = 0; b < m->c.vis_layers; b++) {
            ColiVisionBlock *vb = &m->vblocks[b];
            const float *parts[] = { vb->norm1, vb->norm2, vb->qkv_w, vb->qkv_b,
                                     vb->q_norm, vb->k_norm, vb->proj_w, vb->proj_b,
                                     vb->gate_w, vb->gate_b, vb->up_w, vb->up_b,
                                     vb->down_w, vb->down_b };
            for (size_t k = 0; k < sizeof(parts) / sizeof(*parts); k++)
                free((void *)parts[k]);
        }
        free(m->vblocks);
        const float *tower[] = { m->vision.patch_w, m->vision.patch_b,
                                 m->vision.post_norm, m->vision.down_w,
                                 m->vision.down_b, m->vision.merger_proj,
                                 m->vision.merger_norm_w, m->vision.merger_norm_b,
                                 m->vision.merger_gate, m->vision.merger_up,
                                 m->vision.merger_down };
        for (size_t k = 0; k < sizeof(tower) / sizeof(*tower); k++) free((void *)tower[k]);
    }
    /* La testa puo' essere la tabella degli embedding: liberarla due volte
     * sarebbe un doppio free, non un risparmio. */
    if (m->head.f != m->embed) mat_release(&m->head);
    free((void *)m->embed);
    free((void *)m->final_norm);
    st_destroy(&m->S);
    memset(m, 0, sizeof(*m));
}

/* Il caso pieno: tutti i layer, embedding e testa comprese. */
static void model_load(GModel *m, const char *dir) {
    model_load_range(m, dir, 0, -1, 1);
}

/* ---------- il passaggio completo ----------
 *
 * `vision` sono gli embedding usciti dalla torre, `n_vision` quanti sono: uno
 * per ogni token immagine presente in `tokens`, nello stesso ordine. Il
 * processore ha gia' espanso ogni immagine in altrettanti segnaposto
 * `image_token_id`, quindi qui non c'e' nulla da inserire: si sostituisce la
 * riga dell'embedding testuale con quella della torre e le posizioni restano
 * quelle che sono. Prompt di solo testo passano vision=NULL, n_vision=0. */
/* Canale logprobs (modalita jev). La lettura del prefill qui costa quasi
 * niente: forward_span calcola gia i logit di OGNI posizione e forward_prefill
 * li butta via tenendo solo l'ultima riga. Basta non buttarli.
 *
 * La fotografia invece serve davvero: 34 layer su 68 sono KDA e portano una
 * ricorrenza che non si riavvolge, ed e esattamente quello che dice il
 * commento degli slot piu sotto. Si salvano kda_state e kda_window di ogni
 * layer KDA; le righe DSA non entrano nella foto perche sono indicizzate per
 * posizione e restano dove sono finche la sessione vive. */
static int    g_echo_k = 0;
static unsigned long long g_echo_id = 0;
static Tok   *g_echo_tok = NULL;
static int    g_echo_base = 0;            /* posizione assoluta del primo token letto */
static const float *g_echo_pin_logit = NULL;
static float *g_echo_prev = NULL;         /* ultima riga di logit del pezzo precedente: il
                                           * prefill va a pezzi, e chi predice il primo token
                                           * di un pezzo sta in quello prima */

static void glm_echo(unsigned long long id, int pos, int token,
                     const float *lo, int V, int k){
    char tail[1024]; coli_logprob_tail(tail, sizeof tail, lo, V, token, k);
    char piece[512]; int n = g_echo_tok ? tok_decode(g_echo_tok, &token, 1, piece, (int)sizeof piece) : 0;
    if(n<0) n=0;
    printf("ECHO %llu %d %d%s\n", id, n, pos, tail);
    if(n>0) fwrite(piece,1,(size_t)n,stdout);
    putchar('\n'); fflush(stdout);
}

/* `need`: how many of the last rows get logits. The head is the largest
 * matrix outside the experts (vocab x hidden), and a prefill that keeps only
 * its last row used to compute it for every token anyway. Rows before
 * n - need are left unset. */
static float *forward_span_rows(GModel *m, GSession *s, const int *tokens, int n,
                                const float *vision, int n_vision, int need) {
    coli_team_mode(n <= 8);   /* COLI_TEAM_PIN=1: a decode step's (or a verify's few rows) team pinned, a prompt's free */
    double te = g53p_on() && n == 1 ? now_s() : 0;   /* G53_PHASES: the rows in and out of the layers, the head */
    const Cfg *c = &m->c;
    const int H = c->hc_mult;
    const int start = s->filled;   /* NON 'base': nel ciclo dei layer e' gia' preso */
    if (start + n > s->cap) {
        fprintf(stderr, "context exhausted: %d positions of %d\n", start + n, s->cap);
        exit(1);
    }
    const int D = c->hidden;
    float *streams = malloc((size_t)n * H * D * sizeof(float));
    float *next = malloc((size_t)n * H * D * sizeof(float));
    /* l'embedding entra replicato in ognuno degli H flussi residui; sui token
     * immagine la riga viene dalla torre invece che dalla tabella */
    int consumed = 0;
    for (int t = 0; t < n; t++) {
        const float *row;
        /* Un id fuori dal vocabolario legge oltre la tabella degli embedding.
         * Da CLI sarebbe un errore di battitura; da server e' input di rete. */
        if (tokens[t] < 0 || tokens[t] >= c->vocab) {
            fprintf(stderr, "token %d is outside the vocabulary (0..%d)\n",
                    tokens[t], c->vocab - 1);
            exit(1);
        }
        if (vision && c->image_token >= 0 && tokens[t] == c->image_token) {
            if (consumed >= n_vision) {
                fprintf(stderr, "prompt has more image tokens (%d+) than "
                                "provided embeddings (%d)\n", consumed + 1, n_vision);
                exit(1);
            }
            row = vision + (size_t)consumed++ * D;
        } else {
            row = m->embed + (size_t)tokens[t] * D;
        }
        for (int h = 0; h < H; h++)
            memcpy(streams + ((size_t)t * H + h) * D, row, (size_t)D * sizeof(float));
    }
    /* Avanzare in silenzio con embedding non consumati vorrebbe dire mandare al
     * modello un'immagine diversa da quella che il chiamante crede di aver
     * passato: e' un errore, non un caso limite. */
    if (consumed != n_vision) {
        fprintf(stderr, "%d vision embeddings provided but only %d image tokens "
                        "are present in the prompt\n", n_vision, consumed);
        exit(1);
    }

    if (te) G53P_MARK(G53P_EDGE, te);
    float *through = run_layers(m, s, streams, next, n, start,
                                m->layer_begin, m->layer_end);
    if (te) te = now_s();
    if (!through) {                   /* fermato fra i layer: `filled` non avanza */
        free(next); free(streams);
        return NULL;
    }
    streams = through;

    float *collapsed = malloc((size_t)n * D * sizeof(float));
    float *normed = malloc((size_t)n * D * sizeof(float));
    if (!collapsed || !normed) { fprintf(stderr, "OOM in chiusura\n"); exit(1); }

    /* i flussi si richiudono con una media NON pesata */
    for (int t = 0; t < n; t++)
        for (int d = 0; d < D; d++) {
            float sum = 0.0f;
            for (int h = 0; h < H; h++) sum += streams[((size_t)t * H + h) * D + d];
            collapsed[(size_t)t * D + d] = sum / H;
        }
    for (int t = 0; t < n; t++)
        rms(normed + (size_t)t * D, collapsed + (size_t)t * D, m->final_norm, D, c->eps);
    if (m->mtp.on) {   /* the MTP head's input: the last rows' hidden (after the final norm; GLM53_MTP_PRENORM before it) */
        const int k = n < 3 ? n : 3;
        if (!s->hrow && !(s->hrow = malloc((size_t)3 * D * sizeof(float)))) { fprintf(stderr, "OOM\n"); exit(1); }
        memcpy(s->hrow, (m->mtp.prenorm ? collapsed : normed) + (size_t)(n - k) * D, (size_t)k * D * sizeof(float));
        s->hrow_pos = start + n - k; s->hrow_n = k;
    }

    float *logits = malloc((size_t)n * c->vocab * sizeof(float));
    if (te) G53P_MARK(G53P_EDGE, te);
    double t_head0 = now_s();
    if (need < 1 || need > n) need = n;
    mm(logits + (size_t)(n - need) * c->vocab, &m->head, normed + (size_t)(n - need) * D, need);
    m->t_head += now_s() - t_head0;
    if (te) G53P_MARK(G53P_HEAD, te);
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
    {   /* DUMP=<path> (VK=1 and CUDA=1 builds): every logits row computed, raw f32, for the chains' gates */
        static FILE *dump; static int said;
        if (!said) { said = 1; const char *p = getenv("DUMP"); if (p && *p) dump = fopen(p, "wb"); }
        if (dump) { fwrite(logits + (size_t)(n - need) * c->vocab, sizeof(float), (size_t)need * c->vocab, dump); fflush(dump); }
    }
#endif
    m->forwards++;

    free(normed); free(collapsed);
    free(next); free(streams);
    s->filled = start + n;
    if (te) G53P_MARK(G53P_EDGE, te);
    return logits;
}

static float *forward_span(GModel *m, GSession *s, const int *tokens, int n,
                           const float *vision, int n_vision) {
    return forward_span_rows(m, s, tokens, n, vision, n_vision, n);
}

/* Prefill a pezzi.
 *
 * Un prefill in un colpo solo tiene in memoria i temporanei di tutto il
 * prompt: due banchi di flussi residui per hc_mult, piu' le proiezioni di
 * ogni layer. Su GLM-5.3-Flash sono quasi quattro GB per ottomila token, che
 * e' assurdo per un motore che esiste per stare stretto. A pezzi il lavoro e'
 * lo stesso e i temporanei costano quanto il pezzo.
 *
 * Il pezzo resta grande abbastanza da non buttare via il vantaggio del
 * prefill: gli esperti si leggono da disco una volta per pezzo e per layer,
 * quindi pezzi minuscoli li rileggerebbero in continuazione.
 *
 * Con `keep_all` si tengono i logit di ogni posizione, che serve solo al
 * confronto con l'oracolo; altrimenti si tiene l'ultima riga, che e' l'unica
 * che decide il token successivo.
 *
 * `halt`, se c'e', si chiede prima di ogni pezzo: un client che se n'e' andato
 * a meta' di un prompt lungo non deve tenere il motore occupato fino in fondo.
 * Se dice di fermarsi si torna NULL a un confine di pezzo, dove ogni layer e'
 * avanzato e `filled` dice esattamente quanti token la sessione ha macinato. */
static float *forward_prefill(GModel *m, GSession *s, const int *tokens, int n,
                              const float *vision, int n_vision, int keep_all,
                              int (*halt)(void *), void *halt_arg) {
    const Cfg *c = &m->c;
    const char *setting = getenv("GLM53_PREFILL_CHUNK");
    /* 1024 rows on the CPU (a device chain's budget sets its own below): each chunk reads every layer's experts the RAM
     * cache lacks again, and a chunk's experts take few rows each, each row its own GEMV below 16. GLM-5.3-Flash
     * UD-IQ2_XXS on an i5-13500 with 62 GB, a 900-token prompt: 128 rows 4.7-4.8 tok/s and 888 expert reads a token,
     * 512 5.8-6.0 and 371, 1024 6.5-6.6 and 233, the decode the same; the chunk's buffers about half a GB */
    int chunk = setting ? atoi(setting) : 1024;
#ifdef COLI_VULKAN
    /* the dense chain with a chunk from the budget: blocks of its chunk, so a long
     * prompt's MoE steps are big ones the tier can stream */
    if (!setting && !(g_echo_k > 0 && g_echo_id)) { int r = g53c_prefill_rows(m, s, n); if (r > 0) chunk = r; }
#endif
#ifdef COLI_CUDA
    /* the CUDA chain's chunk: a long prompt's MoE steps big ones the tier can stream */
    if (!setting && !(g_echo_k > 0 && g_echo_id)) { int r = g53u_prefill_rows(m); if (r > 0) chunk = r; }
#endif
    if (chunk < 1) chunk = 1;
#if !defined(_WIN32)
    /* With expert workers a chunk is the unit of disk reads on every worker:
     * each chunk reads a layer's experts again, so a 245-token prompt in two
     * chunks of 128 pays for the whole expert set twice. Unset, the chunk is
     * the whole prompt, up to GLM53_CLUSTER_CHUNK tokens (one chunk instead of
     * two took that prompt's prefill from 618 s to 454 s on two SATA-SSD
     * workers; see docs/experiments/glm53-cluster-prefill-chunk-2026-10-07). */
    if (g_glm53_cluster_n && !setting) {
        chunk = n < GLM53_CLUSTER_CHUNK ? n : GLM53_CLUSTER_CHUNK;
        if (glm53_verbose_level())
            fprintf(stderr, "[CLUSTER] prefill chunk %d tokens (%s)\n", chunk,
                    chunk == n ? "the whole prompt"
                               : "GLM53_CLUSTER_CHUNK; GLM53_PREFILL_CHUNK overrides");
    }
    /* A worker takes at most GLM53_CLUSTER_MAX_ROWS token rows per request,
     * and one chunk can route every token's top-k to the same worker. */
    if (g_glm53_cluster_n && (uint64_t)chunk * c->topk > GLM53_CLUSTER_MAX_ROWS) {
        const int most = (int)(GLM53_CLUSTER_MAX_ROWS / (unsigned)c->topk);
        static int told = 0;
        if (!told++)
            fprintf(stderr, "[CLUSTER] GLM53_PREFILL_CHUNK=%d lowered to %d: a worker request "
                            "holds at most %u rows\n", chunk, most, GLM53_CLUSTER_MAX_ROWS);
        chunk = most;
    }
#endif
    if (chunk > n) chunk = n;

    float *all = keep_all ? malloc((size_t)n * c->vocab * sizeof(float)) : NULL;
    if (keep_all && !all) { fprintf(stderr, "OOM allocating prefill logits\n"); exit(1); }
    float *last = NULL;
    int used_vision = 0;

    for (int at = 0; at < n; at += chunk) {
        if (halt && halt(halt_arg)) {
            free(all);
            free(last);
            return NULL;
        }
        const int here = at + chunk <= n ? chunk : n - at;
        /* Gli embedding dell'immagine vanno divisi come i token: a ogni pezzo
         * quelli dei segnaposto che contiene, altrimenti il conto non torna e
         * il motore si ferma -- che e' quello che deve fare. */
        int mine = 0;
        if (vision && c->image_token >= 0)
            for (int i = 0; i < here; i++)
                if (tokens[at + i] == c->image_token) mine++;
        /* Lo stato KDA di inizio pezzo, per poter buttare un pezzo fermato a
         * meta'. Una copia per pezzo (~149 MiB su GLM-5.3-Flash), niente in
         * confronto al pezzo; se non si riesce ad allocarla, per questo pezzo
         * si guarda solo al confine, come prima. */
        static Glm53PinState *chunk_start = NULL;
        if (halt && glm53_state_capture(m, &chunk_start, s)) {
            g_layer_halt = halt;
            g_layer_halt_arg = halt_arg;
        }
        /* senza keep_all e senza echo serve solo l'ultima riga del pezzo */
        const int need = keep_all || (g_echo_k > 0 && g_echo_id) ? here : 1;
        float *part = forward_span_rows(m, s, tokens + at, here,
                                        vision ? vision + (size_t)used_vision * c->hidden : NULL,
                                        mine, need);
        g_layer_halt = NULL;
        g_layer_halt_arg = NULL;
        if (!part) {
            glm53_state_restore(m, chunk_start, s);
            if (getenv("GLM53_VERBOSE"))
                fprintf(stderr, "HALT layer %d of %d%s, back to %d\n",
                        g_halted_at_layer, c->n_layers,
                        g_halted_on_device ? " on the device" : "", s->filled);
            free(all);
            free(last);
            return NULL;
        }
        used_vision += mine;
        if (keep_all) {
            memcpy(all + (size_t)at * c->vocab, part,
                   (size_t)here * c->vocab * sizeof(float));
            free(part);
        } else {
            /* La posizione p predice il token p+1: il predittore del token in
             * `at+i` sta in `at+i-1`, che e la riga i-1 di questo pezzo, o
             * l'ultima del pezzo prima, o la fotografia per il primissimo. */
            if (g_echo_k > 0 && g_echo_id) {
                for (int i = 0; i < here; i++) {
                    const float *pred;
                    if (at + i == 0)   pred = g_echo_pin_logit;
                    else if (i == 0)   pred = g_echo_prev;
                    else               pred = part + (size_t)(i - 1) * c->vocab;
                    glm_echo(g_echo_id, g_echo_base + at + i, tokens[at + i],
                             pred, c->vocab, pred ? g_echo_k : 0);
                }
                if (!g_echo_prev)
                    g_echo_prev = malloc((size_t)c->vocab * sizeof(float));
                if (g_echo_prev)
                    memcpy(g_echo_prev, part + (size_t)(here - 1) * c->vocab,
                           (size_t)c->vocab * sizeof(float));
            }
            free(last);
            last = part;
            if (here > 1) {
                /* si tiene solo l'ultima riga */
                float *tail = malloc((size_t)c->vocab * sizeof(float));
                if (!tail) { fprintf(stderr, "OOM allocating logits\n"); exit(1); }
                memcpy(tail, last + (size_t)(here - 1) * c->vocab,
                       (size_t)c->vocab * sizeof(float));
                free(last);
                last = tail;
            }
        }
    }
    if (vision && used_vision != n_vision) {
        fprintf(stderr, "%d vision embeddings provided but %d placeholders are present in the prompt\n",
                n_vision, used_vision);
        exit(1);
    }
    return keep_all ? all : last;
}

/* Il passaggio senza sessione: apre, macina tutto, chiude. E' quello che usano
 * gli oracoli, dove il punto e' il risultato e non il tempo. */
static float *forward(GModel *m, const int *tokens, int n,
                      const float *vision, int n_vision) {
    GSession *s = session_open(m, n);
    float *logits = forward_span(m, s, tokens, n, vision, n_vision);
    session_close(m, s);
    return logits;
}

/* ---------- the MTP head's drafts ----------
 * A decode step feeds the token it picked (`next`, position p) and the head's draft d of p + 1 together; the main model's
 * two rows give p + 1's distribution and, when the pick there is d, p + 2's: two tokens for about the cost of one (a
 * GB10's dense GEMVs take 2 rows in the time of 1, the routed experts the union of their picks). A pick other than d
 * puts the KDA state back to where the first row left it (the CUDA chain's copies on the card, run_layers' on the
 * CPU; the latent rows are by position) and drops the second row. The head's input for a main position i is that
 * row's hidden (after the final norm) and the token at i + 1: eh_proj [enorm(embed(t)); hnorm(h)], its block (MLA with
 * the k-pooled indexer, then the MoE, no hyper-connections), shared_head.norm, the model's head. Its cache starts with
 * the turn's decode (no prompt rows). Greedy or sampled alike: the pick at p + 1 is drawn from the main model's row as
 * without a draft, the draft only decides whether p + 2's row is used. */
static void g53_mtp_ffn(GModel *m, const float *x, int rows, float *out) {
    const Cfg *c = &m->c;
    const int D = c->hidden, E = c->n_experts, K = c->topk, I = c->moe_inter, W = c->moe_inter * (c->n_shared > 1 ? c->n_shared : 1);
    GLayer *l = &m->mtp.l;
    float *sc = malloc((size_t)rows * E * sizeof(float)), *sg = malloc((size_t)rows * W * sizeof(float));
    float *su = malloc((size_t)rows * W * sizeof(float)), *tmp = malloc((size_t)D * sizeof(float));
    int *pick = malloc((size_t)K * sizeof(int)); float *pw = malloc((size_t)K * sizeof(float));
    if (!sc || !sg || !su || !tmp || !pick || !pw) { fprintf(stderr, "OOM in the MTP head\n"); exit(1); }
    g53_router_dots(l->router, E, D, x, rows, sc);
    mlp3_rows(out, x, rows, &l->rg, &l->ru, &l->rd, c->swiglu_limit, sg, su);
    for (int t = 0; t < rows; t++) {   /* ffn_layer_ex's picks: the bias for the choice, the sigmoid for the weight */
        float *score = sc + (size_t)t * E, total = 0.f;
        for (int e = 0; e < E; e++) score[e] = sigmoidf_(score[e]);
        for (int k = 0; k < K; k++) {
            int best = -1; float value = -INFINITY;
            for (int e = 0; e < E; e++) {
                int used = 0;
                for (int j = 0; j < k; j++) if (pick[j] == e) { used = 1; break; }
                const float choice = score[e] + (l->rbias ? l->rbias[e] : 0.f);
                if (!used && choice > value) { value = choice; best = e; }
            }
            pick[k] = best < 0 ? 0 : best; pw[k] = score[pick[k]]; total += pw[k];
        }
        for (int k = 0; k < K; k++) {
            const int e = pick[k];
            if (!m->mtp.loaded[e]) {   /* its first pick: read, and kept on the CPU */
                const char *P = m->prefix; const int Ly = c->n_layers;
                l->eg[e] = load_mat(m, I, D, "%slayers.%d.mlp.experts.%d.gate_proj.weight", P, Ly, e);
                l->eu[e] = load_mat(m, I, D, "%slayers.%d.mlp.experts.%d.up_proj.weight", P, Ly, e);
                l->ed[e] = load_mat(m, D, I, "%slayers.%d.mlp.experts.%d.down_proj.weight", P, Ly, e);
                l->eg[e].resident = l->eu[e].resident = l->ed[e].resident = 0;
                m->mtp.loaded[e] = 1;
            }
            mlp3(tmp, x + (size_t)t * D, &l->eg[e], &l->eu[e], &l->ed[e], c->swiglu_limit, sg, su);
            const float w = pw[k] / (total + 1e-20f) * c->routed_scale;
            float *dst = out + (size_t)t * D;
            for (int d = 0; d < D; d++) dst[d] += w * tmp[d];
        }
    }
    free(pw); free(pick); free(tmp); free(su); free(sg); free(sc);
}
/* the pairs (h[r], tok[r]) of main positions pos.. through the head at its rows pos..; the last row's draft (its
 * argmax), -1 when the head cannot run */
static int g53_mtp_run(GModel *m, GSession *s, const float *h, const int *tok, int rows, int pos) {
    const Cfg *c = &m->c; const int D = c->hidden;
    GLayer *l = &m->mtp.l;
    if (!s->mtp.latent) {
        s->mtp.latent = malloc((size_t)s->cap * c->kv_lora * sizeof(float));
        s->mtp.ikeys = malloc((size_t)s->cap * c->index_hd * sizeof(float));
        s->mtp.igates = malloc((size_t)s->cap * c->index_hd * sizeof(float));
        if (!s->mtp.latent || !s->mtp.ikeys || !s->mtp.igates) {
            free(s->mtp.latent); free(s->mtp.ikeys); free(s->mtp.igates);
            s->mtp.latent = s->mtp.ikeys = s->mtp.igates = NULL;
            return -1;
        }
    }
    if (pos + rows > s->cap) return -1;
    float *cat = malloc((size_t)rows * 2 * D * sizeof(float)), *x = malloc((size_t)rows * D * sizeof(float));
    float *nrm = malloc((size_t)rows * D * sizeof(float)), *br = malloc((size_t)rows * D * sizeof(float));
    float *lo = malloc((size_t)c->vocab * sizeof(float));
    if (!cat || !x || !nrm || !br || !lo) { fprintf(stderr, "OOM in the MTP head\n"); exit(1); }
    for (int r = 0; r < rows; r++) {
        float *e = cat + (size_t)r * 2 * D + (m->mtp.swap ? D : 0), *hh = cat + (size_t)r * 2 * D + (m->mtp.swap ? 0 : D);
        rms(e, m->embed + (size_t)tok[r] * D, m->mtp.enorm, D, c->eps);
        rms(hh, h + (size_t)r * D, m->mtp.hnorm, D, c->eps);
    }
    double tp = now_s(), tq;
#define G53MTP_PART(k) (tq = now_s(), m->mtp.t_part[k] += tq - tp, tp = tq)
    mm(x, &m->mtp.eh, cat, rows);
    G53MTP_PART(0);
    for (int r = 0; r < rows; r++) rms(nrm + (size_t)r * D, x + (size_t)r * D, l->in_ln, D, c->eps);
    mla_layer_from(c, l, nrm, rows, br, &s->mtp, pos, s->mtp_from);
    G53MTP_PART(1);
    for (size_t i = 0; i < (size_t)rows * D; i++) x[i] += br[i];
    for (int r = 0; r < rows; r++) rms(nrm + (size_t)r * D, x + (size_t)r * D, l->post_ln, D, c->eps);
    g53_mtp_ffn(m, nrm, rows, br);
    G53MTP_PART(2);
    for (size_t i = 0; i < (size_t)rows * D; i++) x[i] += br[i];
    rms(nrm, x + (size_t)(rows - 1) * D, m->mtp.norm, D, c->eps);
    mm(lo, &m->head, nrm, 1);
    G53MTP_PART(3);
#undef G53MTP_PART
    int best = 0;
    for (int i = 1; i < c->vocab; i++) if (lo[i] > lo[best]) best = i;
    free(lo); free(br); free(nrm); free(x); free(cat);
    return best;
}
/* a rejected draft: the session back to the verify's row r (of its rows starting at vstart), its KDA state as that row
 * left it */
static void g53_mtp_rollback(GModel *m, GSession *s, int vstart, int r) {
    const Cfg *c = &m->c;
    int done = 0;
#ifdef COLI_CUDA
    done = g53u_rollback(m, s, r);
#endif
    if (!done && s->keep_cpu > r + 1 && s->kst[r]) {
        const size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd, nw = (size_t)3 * c->kda_proj * c->conv_k;
        for (int i = 0; i < c->n_layers; i++) {
            if (c->is_full[i] || !s->kst[r][i]) continue;
            memcpy(s->layer[i].kda_state, s->kst[r][i], ns * sizeof(float));
            memcpy(s->layer[i].kda_window, s->kwin[r][i], nw * sizeof(float));
        }
#ifdef COLI_CUDA
        g53u_host_wrote(s);
#endif
        done = 1;
    }
    if (!done) {
        fprintf(stderr, "[glm53] MTP: a rejected draft with no state kept to go back to -- stopping (GLM53_MTP=0: no drafts)\n");
        exit(1);
    }
    s->keep_cpu = 0;
    s->filled = vstart + r + 1;
    if (s->hrow_pos == vstart && s->hrow_n > r + 1) s->hrow_n = r + 1;
    m->mtp.rollbacks++;
}

/* ---------- CLI ----------
 * Due modi, entrambi pensati per essere confrontati con ref.json:
 *   --ids a,b,c            teacher forcing: stampa l'argmax a ogni posizione
 *   --ids a,b,c --greedy N genera N token continuando dal prompt
 * Il tokenizzatore non serve: l'oracolo parla in id. */
static int argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

/* Gli id di fine generazione. GLM ne dichiara piu' di uno (fine turno, fine
 * testo, fine blocco strumenti) e fermarsi solo sul primo vuol dire vedere il
 * modello continuare a parlare oltre la sua risposta. Vengono da
 * generation_config.json, o da config.json (top level o text_config) quando
 * quel file non c'e': un container convertito senza generation_config.json
 * non si fermava mai (#1478). */
static int load_stops(const char *dir, int *out, int max) {
    const char *source = "";
    int n = coli_load_stop_ids(dir, out, max, &source);
    static int noted = 0;
    if (!noted) {
        noted = 1;
        if (n) fprintf(stderr, "[glm53] %d stop id(s) from %s\n", n, source);
        else fprintf(stderr, "[glm53] no eos_token_id in generation_config.json or config.json: "
                             "generation stops only at the token limit\n");
    }
    return n;
}

/* ================= protocollo serve =================
 *
 * Due protocolli sulla stessa pipa, come gli altri motori (docs/serve_protocol.md):
 * il mux con SERVE_BATCH=1, che e' quello che parlano openai_server.py e
 * `coli web`, e quello interattivo con SERVE=1 da solo, che usa `coli chat`.
 * Le righe escono una per write con fflush, e su Windows i due capi vanno messi
 * in binario prima di tutto: la traduzione CRLF del CRT rovina i sentinelli e
 * blocca le letture a byte contati (#195).
 *
 * Le richieste portano un indice di slot KV. Qui viene accettato e non usato:
 * questo motore riprefilla ogni volta invece di riprendere la conversazione da
 * dove era. E' piu' lento e non e' sbagliato, e il giorno che ci sara' una
 * cache il protocollo non cambia. */
/* noinline: GCC 16.1 (MSYS2 UCRT64) crashes in its IPA inliner when this
 * clock is inlined into run_layers/forward_span at every phase timer; the
 * bisect on the CI runner points at the inlining, not the timers, and a call
 * per phase costs nothing next to a layer. */
__attribute__((noinline)) static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static double rss_gb(void) { return compat_rss_gb(); }

static float g_temp = 0.0f, g_topp = 1.0f;

/* Confronto per qsort. Una funzione annidata sarebbe piu' comoda ma e'
 * un'estensione GCC, e questo file deve compilare anche con MSVC. */
#include "glm53_exact_nucleus.h"
/* Opt-in until target-platform full-model qualification is available.
 * The fallback retains the original qsort input, including its tie behavior. */
static int g_glm53_nucleus = -1;
static int glm53_nucleus_enabled(void) {
    if (g_glm53_nucleus < 0) {
        const char *value = getenv("GLM53_NUCLEUS");
        g_glm53_nucleus = value && !strcmp(value, "1");
    }
    return g_glm53_nucleus;
}
static const float *g_sort_key = NULL;
static int compare_by_probability(const void *a, const void *b) {
    const int x = *(const int *)a, y = *(const int *)b;
    if (g_sort_key[x] < g_sort_key[y]) return 1;
    if (g_sort_key[x] > g_sort_key[y]) return -1;
    return 0;
}

/* Temperatura piu' nucleus. Con temperatura nulla e' argmax e basta. */
static int sample_token_rng(const float *logits, int vocab, uint64_t *rng) {
    coli_logit_dump(logits, vocab);
    if (g_temp <= 1e-4f) return argmax(logits, vocab);
    static float *probability = NULL;
    static int *order = NULL;
    static int room = 0;
    if (room < vocab) {
        probability = realloc(probability, (size_t)vocab * sizeof(float));
        order = realloc(order, (size_t)vocab * sizeof(int));
        room = vocab;
        if (!probability || !order) { fprintf(stderr, "OOM in sampling\n"); exit(1); }
    }
    float top = -INFINITY;
    for (int i = 0; i < vocab; i++) if (logits[i] > top) top = logits[i];
    double total = 0.0;
    const float inverse = 1.0f / g_temp;
    for (int i = 0; i < vocab; i++) {
        probability[i] = expf((logits[i] - top) * inverse);
        total += probability[i];
        order[i] = i;
    }
    for (int i = 0; i < vocab; i++) probability[i] = (float)(probability[i] / total);

    /* nucleus: si ordina per probabilita' e si taglia dove la somma supera
     * top_p. Con vocab 154880 l'ordinamento pieno costa, ma succede una volta
     * per token e il token costa incomparabilmente di piu'. */
    g_sort_key = probability;
    double cumulative = 0.0;
    int keep = vocab;
    if (glm53_nucleus_enabled()) {
        g53_nucleus_order(probability, vocab, g_topp, order,
                          &keep, &cumulative, compare_by_probability);
    } else {
        qsort(order, (size_t)vocab, sizeof(int), compare_by_probability);
        for (int i = 0; i < vocab; i++) {
            cumulative += probability[order[i]];
            if (cumulative >= g_topp) { keep = i + 1; break; }
        }
    }
    double pick = (rng ? coli_rng_u01(rng) : (double)rand() / ((double)RAND_MAX + 1.0)) * cumulative;
    double walk = 0.0;
    for (int i = 0; i < keep; i++) {
        walk += probability[order[i]];
        if (walk >= pick) return order[i];
    }
    return order[0];
}
static int sample_token(const float *logits, int vocab) {
    return sample_token_rng(logits, vocab, NULL);
}

/* ---------- slot KV ----------
 *
 * Un turno di chat rende tutta la conversazione da capo, quindi il prompt del
 * secondo turno comincia con quello del primo piu' la risposta che il motore
 * ha appena dato. Tenere la sessione dello slot e ripartire da dove il prefisso
 * smette di combaciare fa pagare solo la parte nuova.
 *
 * Il riuso vale solo in avanti. Lo stato ricorrente dei layer KDA non si
 * riavvolge: la cache DSA si potrebbe troncare, essendo posizionale, ma la
 * ricorrenza no, e fingere il contrario darebbe risposte sbagliate in silenzio.
 * Se il prompt nuovo non estende quello vecchio, la sessione si rifa'. */
#define GLM53_MAX_SLOTS 16

typedef struct {
    GSession *session;
    int *tokens;                          /* la sequenza che lo slot tiene */
    /* La stessa sequenza, con ogni segnaposto immagine al posto del suo id
     * porta l'impronta dei byte che la torre ha visto (kv_image_key.h): due
     * foto diverse hanno gli stessi id, e il confronto che decide il riuso
     * deve distinguerle. Gli scatti (pins) confrontano gli id e passano da
     * qui per le posizioni immagine. */
    uint64_t *keys;
    int n, cap;
    /* Scatti dello stato (SUBMIT pin=1): la ricorrenza KDA, gli id e i logit
     * finali. Piu di uno perche i prefissi utili sono annidati: le istruzioni
     * condivise da mille richieste e istruzioni+domanda condivise dalle
     * alternative di una sola (pin_pool.h). La sessione ci sta dentro per
     * identita: se lo slot ne ha aperta un'altra, le righe DSA di quelle
     * posizioni non esistono piu e gli scatti non valgono niente. */
    ColiPinPool pins;
    GSession *pin_session;
    /* Dove riprendere il turno appena finito, se il prossimo prompt e' la
     * sua storia esatta (un Continue dopo una disconnessione) o la sua storia
     * senza gli spazi finali (lo stesso Continue, dopo che il gateway ha
     * tolto gli spazi in coda). Valgono solo per il turno subito dopo: ogni
     * turno li decide, li azzera, e li riscrive alla fine.
     *
     * tail_logit: la riga che predice la posizione `filled`, cioe' lo stato
     * finale della sessione. Senza, un prompt uguale alla cache non avrebbe
     * niente da macinare e quindi nessun logit, e si rifarebbe da capo.
     *
     * blank: lo stato KDA com'era prima del primo token di spazi dell'ultima
     * corsa generata, con la riga che quel token l'ha scelto. E' il solo
     * riavvolgimento che serve: il gateway toglie gli spazi in coda a un turno
     * da continuare, quindi il Continue arriva corto di quella corsa. */
    float *tail_logit;
    int tail_len;
    Glm53PinState *blank;
    float *blank_logit;
    int blank_len;
} KVSlot;

static KVSlot g_slots[GLM53_MAX_SLOTS];
static int g_slot_context = 0;

static void slots_init(const GModel *m) {
    const char *setting = getenv("KV_SLOTS");
    g_n_slots = setting ? atoi(setting) : 1;
    if (g_n_slots < 1) g_n_slots = 1;
    if (g_n_slots > GLM53_MAX_SLOTS) g_n_slots = GLM53_MAX_SLOTS;
    const char *context = getenv("GLM53_MAXT");
    g_slot_context = context ? atoi(context) : 8192;
    if (g_slot_context < 64) g_slot_context = 64;
    if (getenv("GLM53_VERBOSE"))
        fprintf(stderr, "KV slots: %d with %d positions each\n", g_n_slots, g_slot_context);
    (void)m;
}

/* Uno scatto muore con la sessione che descrive. */
static void glm53_pin_state_free(void *v) {
    Glm53PinState *st = (Glm53PinState *)v;
    if (!st) return;
    for (int i = 0; i < st->n_layers; i++) {
        if (st->state)  free(st->state[i]);
        if (st->window) free(st->window[i]);
    }
    free(st->state); free(st->window); free(st);
}

static void slot_pin_drop(const GModel *m, KVSlot *slot) {
    (void)m;
    coli_pin_pool_clear(&slot->pins, glm53_pin_state_free);
    slot->pin_session = NULL;
}

static int slot_pin_save(const GModel *m, KVSlot *slot, const int *tokens, int n,
                         const float *logit) {
    const Cfg *c = &m->c;
    if (!slot->session || n < 1 || !logit) return 0;
    /* Sessione nuova: gli scatti vecchi parlano di righe DSA che non esistono
     * piu, e rimetterli risponderebbe da posizioni inventate, in silenzio. */
    if (slot->pin_session != slot->session) slot_pin_drop(m, slot);
#ifdef COLI_CUDA
    g53u_sync_host(m, slot->session);   /* the CUDA chain may hold the newest state */
#endif
#ifdef COLI_VULKAN
    g53c_sync_host(m, slot->session);   /* the dense chain may hold the newest state */
#endif
    coli_pin_pool_init(&slot->pins, c->vocab);
    ColiPin *k = coli_pin_store(&slot->pins, tokens, n, logit);
    if (!k) return 0;
    const size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd;
    const size_t nw = (size_t)3 * c->kda_proj * c->conv_k;
    Glm53PinState *st = (Glm53PinState *)k->state;
    if (st && st->n_layers != c->n_layers) { glm53_pin_state_free(st); st = NULL; }
    if (!st) {
        st = (Glm53PinState *)calloc(1, sizeof(*st));
        if (!st) { k->len = 0; return 0; }
        st->n_layers = c->n_layers;
        st->state  = (float **)calloc((size_t)c->n_layers, sizeof(float *));
        st->window = (float **)calloc((size_t)c->n_layers, sizeof(float *));
        if (!st->state || !st->window) { glm53_pin_state_free(st); k->len = 0; return 0; }
        for (int i = 0; i < c->n_layers; i++) {
            if (c->is_full[i] || !slot->session->layer[i].kda_state) continue;
            st->state[i]  = (float *)malloc(ns * sizeof(float));
            st->window[i] = (float *)malloc(nw * sizeof(float));
            if (!st->state[i] || !st->window[i]) { glm53_pin_state_free(st); k->len = 0; return 0; }
        }
    }
    for (int i = 0; i < c->n_layers; i++) {
        GLayerState *ls = &slot->session->layer[i];
        if (c->is_full[i] || !ls->kda_state || !st->state[i]) continue;
        memcpy(st->state[i],  ls->kda_state,  ns * sizeof(float));
        memcpy(st->window[i], ls->kda_window, nw * sizeof(float));
    }
    k->state = st;
    slot->pin_session = slot->session;
    return 1;
}

/* Rimette lo scatto piu profondo che sia un prefisso stretto di questo prompt,
 * se la sessione che l'ha prodotto e ancora quella dello slot. Torna quante
 * posizioni sono gia' fatte, 0 se non si applica. */
static int slot_pin_restore(const GModel *m, KVSlot *slot, const int *tokens, int n,
                            int common) {
    const Cfg *c = &m->c;
    if (!slot->session || slot->pin_session != slot->session) return 0;
    const size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd;
    const size_t nw = (size_t)3 * c->kda_proj * c->conv_k;
    int s = coli_pin_best(&slot->pins, tokens, n);
    while (s >= 0) {
        ColiPin *k = &slot->pins.slot[s];
        Glm53PinState *st = (Glm53PinState *)k->state;
        /* Lo scatto porta lo stato KDA, non le righe DSA: quelle sono della
         * sessione, e un ramo rimesso a una profondita' minore le puo' aver
         * riscritte con altri token. Che gli id combacino con la RICHIESTA
         * non basta; devono combaciare con la storia dello slot, che e' la
         * sola descrizione di cosa le righe tengono davvero (come
         * kv_prefix_holds per gli altri motori, #1650). E `common`, le
         * posizioni su cui la richiesta e la storia concordano per CHIAVE,
         * deve coprire lo scatto: sui segnaposto immagine gli id combaciano
         * sempre, l'impronta della foto no. */
        if (st && k->len <= slot->session->filled && k->len <= slot->n &&
            k->len <= common &&
            !memcmp(k->ids, slot->tokens, (size_t)k->len * sizeof(int))) {
            for (int i = 0; i < c->n_layers; i++) {
                GLayerState *ls = &slot->session->layer[i];
                if (c->is_full[i] || !ls->kda_state || !st->state[i]) continue;
                memcpy(ls->kda_state,  st->state[i],  ns * sizeof(float));
                memcpy(ls->kda_window, st->window[i], nw * sizeof(float));
            }
#ifdef COLI_CUDA
            g53u_host_wrote(slot->session);   /* the CUDA chain's copy goes up again */
#endif
#ifdef COLI_VULKAN
            g53c_host_wrote(slot->session);   /* the dense chain's copy goes up again */
#endif
            slot->session->filled = k->len;
            coli_pin_touch(&slot->pins, s);
            return k->len;
        }
        k->len = 0;   /* posizioni che non ci sono, o righe che non sono piu' sue */
        s = coli_pin_best(&slot->pins, tokens, n);
    }
    return 0;
}

/* A valid live extension already owns newer recurrent state than an older
 * pin. Only restore a pin when live reuse failed or a predictor is needed
 * for logprobs/images. Keep that distinction at the actual request callsite. */
static int slot_pin_for_request(const GModel *m, KVSlot *slot, const int *tokens,
                                int n, int common, int live_shared,
                                int needs_predictor) {
    if (live_shared > 0 && !needs_predictor) return 0;
    return slot_pin_restore(m, slot, tokens, n, common);
}

/* Lo stato KDA della sessione, dentro o fuori da uno scatto. Il buffer si
 * alloca la prima volta e poi si riusa (~149 MiB), 34 strati lineari da
 * 64x128x128 piu' la finestra della convoluzione. */
static int glm53_state_capture(const GModel *m, Glm53PinState **into, const GSession *s) {
    const Cfg *c = &m->c;
#ifdef COLI_CUDA
    g53u_sync_host(m, s);   /* the CUDA chain may hold the newest state */
#endif
#ifdef COLI_VULKAN
    g53c_sync_host(m, s);   /* the dense chain may hold the newest state */
#endif
    const size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd;
    const size_t nw = (size_t)3 * c->kda_proj * c->conv_k;
    Glm53PinState *st = *into;
    if (!st) {
        st = (Glm53PinState *)calloc(1, sizeof(*st));
        if (!st) return 0;
        st->n_layers = c->n_layers;
        st->state  = (float **)calloc((size_t)c->n_layers, sizeof(float *));
        st->window = (float **)calloc((size_t)c->n_layers, sizeof(float *));
        if (!st->state || !st->window) { glm53_pin_state_free(st); return 0; }
        for (int i = 0; i < c->n_layers; i++) {
            if (c->is_full[i] || !s->layer[i].kda_state) continue;
            st->state[i]  = (float *)malloc(ns * sizeof(float));
            st->window[i] = (float *)malloc(nw * sizeof(float));
            if (!st->state[i] || !st->window[i]) { glm53_pin_state_free(st); return 0; }
        }
        *into = st;
    }
    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_full[i] || !s->layer[i].kda_state || !st->state[i]) continue;
        memcpy(st->state[i],  s->layer[i].kda_state,  ns * sizeof(float));
        memcpy(st->window[i], s->layer[i].kda_window, nw * sizeof(float));
    }
    return 1;
}

static void glm53_state_restore(const GModel *m, const Glm53PinState *st, GSession *s) {
    const Cfg *c = &m->c;
#ifdef COLI_CUDA
    g53u_host_wrote(s);   /* the CUDA chain's copy goes up again */
#endif
#ifdef COLI_VULKAN
    g53c_host_wrote(s);   /* the dense chain's copy goes up again */
#endif
    const size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd;
    const size_t nw = (size_t)3 * c->kda_proj * c->conv_k;
    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_full[i] || !s->layer[i].kda_state || !st->state[i]) continue;
        memcpy(s->layer[i].kda_state,  st->state[i],  ns * sizeof(float));
        memcpy(s->layer[i].kda_window, st->window[i], nw * sizeof(float));
    }
}

static void slot_reset(const GModel *m, KVSlot *slot) {
    slot_pin_drop(m, slot);
    if (slot->session) session_close(m, slot->session);
    slot->session = NULL;
    slot->n = 0;
    free(slot->tail_logit);
    slot->tail_logit = NULL;
    slot->tail_len = 0;
    slot->blank_len = 0;          /* il buffer resta: si riusa alla prossima corsa */
}

/* Quanti token iniziali lo slot ha gia' in cache e puo' tenere. Il confronto
 * e' per chiave, non per id: su un segnaposto immagine la chiave e' la foto. */
static int slot_shared(const KVSlot *slot, const uint64_t *keys, int n) {
    return kv_keys_shared(slot->keys, slot->n, keys, n);
}

static void slot_remember(KVSlot *slot, const int *tokens, const uint64_t *keys, int n) {
    if (n > slot->cap) {
        slot->tokens = realloc(slot->tokens, (size_t)n * sizeof(int));
        slot->keys = realloc(slot->keys, (size_t)n * sizeof(uint64_t));
        if (!slot->tokens || !slot->keys) {
            fprintf(stderr, "OOM allocating slot history\n"); exit(1);
        }
        slot->cap = n;
    }
    if (n > 0) {
        memcpy(slot->tokens, tokens, (size_t)n * sizeof(int));
        memcpy(slot->keys, keys, (size_t)n * sizeof(uint64_t));
    }
    slot->n = n;
}

/* Un'immagine annunciata prima della richiesta a cui appartiene.
 *
 * Il protocollo porta testo; le patch sono binarie e grosse, quindi arrivano
 * con un frame loro (IMAGE) subito prima del SUBMIT con lo stesso id. Il
 * motore la tiene da parte finche' quella richiesta non arriva, e se arriva
 * un'altra immagine prima la vecchia si butta: tenere quella sbagliata
 * vorrebbe dire rispondere sulla foto precedente senza dirlo. */
typedef struct {
    unsigned long long id;
    float *patches;
    size_t bytes;                         /* quanti ne porta: l'impronta li legge tutti */
    int grid_h, grid_w;
} PendingImage;

static PendingImage g_pending = {0, NULL, 0, 0, 0};

static void pending_clear(void) {
    free(g_pending.patches);
    g_pending.patches = NULL;
    g_pending.id = 0;
}

typedef struct {
    unsigned long long id;
    int slot, max_tokens;
    float temp, top_p;
    char *payload;
    int plen;
    int logprobs, pin;   /* SUBMIT logprobs=k / pin=1 */
    int has_seed; uint64_t rng;   /* SUBMIT seed=<n>: per-request sampler state (#1698) */
} ServeReq;

static int g_stop[16], g_nstop = 0;

/* Gli stop, con la regola che gli altri motori hanno imparato a caro prezzo.
 *
 * In modalita' batch resta solo il vero fine testo. I marcatori di ruolo sono
 * un confine che possiede il server Python, e tenerli come stop duri taglia la
 * generazione nel momento in cui il modello apre un blocco strumenti, perche'
 * il rumore dell'argmax a int4 preferisce l'id di uno stop al '<' giusto
 * (#401). Con SERVE=1 e basta, invece, `coli chat` non ha nessun filtro a
 * valle e gli stop gli servono tutti. */
static void arm_stops(const char *dir, Tok *tokenizer, int batched) {
    g_nstop = load_stops(dir, g_stop, 16);
    if (!batched && tokenizer)
        for (int id = 0; id < tokenizer->n_ids && g_nstop < 16; id++) {
            if (!tokenizer->id_special[id]) continue;
            int seen = 0;
            for (int i = 0; i < g_nstop; i++) if (g_stop[i] == id) seen = 1;
            if (!seen) g_stop[g_nstop++] = id;
        }
    fprintf(stderr, "[stop] %d stop tokens:", g_nstop);
    for (int i = 0; i < g_nstop; i++) fprintf(stderr, " %d", g_stop[i]);
    fprintf(stderr, "%s\n", batched ? " (batch mode: end-of-text only)" : "");
}

static int is_stop(int token) {
    for (int i = 0; i < g_nstop; i++) if (token == g_stop[i]) return 1;
    return 0;
}

static void serve_line(const char *format, ...) {
    va_list args; va_start(args, format);
    vprintf(format, args);
    va_end(args);
    fflush(stdout);
}

/* Un token decodificato verso il server, con la sua lunghezza in byte. */
static void serve_data(unsigned long long id, const char *text, int n) {
    printf("DATA %llu %d\n", id, n);
    fwrite(text, 1, (size_t)n, stdout);
    putchar('\n');
    fflush(stdout);
}

/* Come serve_data ma con la coda numerica del canale logprobs. Si usa solo se
 * la richiesta l'ha chiesto: senza, il frame e quello di sempre. */
static void serve_data_lp(unsigned long long id, const char *text, int n,
                          const char *tail) {
    printf("DATA %llu %d%s\n", id, n, tail ? tail : "");
    if (n > 0) fwrite(text, 1, (size_t)n, stdout);
    putchar('\n');
    fflush(stdout);
}

/* Una richiesta intera, o 0 su EOF. Il payload si legge a byte contati, non a
 * righe: puo' contenerne.
 *
 * The frames go through serve_codec.h, as for the sibling engines, with this engine's
 * numeric request ids and its limits (an image up to 256 MiB, a prompt up to 16 MiB, the
 * second checked once the payload is consumed). A frame the stream cannot be trusted after
 * -- a payload that does not end on its newline, a short read, a refused SUBMIT or IMAGE
 * header -- comes back as BAD_FRAME, which the callers answer, and the session then ends:
 * every later read is end of input, as on Kimi K3 and OLMoE, instead of reading the rest of
 * the stream as commands. A DECIDE (no decision head here) is consumed and skipped. */
#define GLM53_MAX_PROMPT_BYTES (1u << 24)
static const ColiServeWireProfile g53_wire = {
    .max_header_bytes = 511,
    .max_payload_bytes = 1u << 28,
    .require_exact_lf = 1,
};
static int g53_input_lost;   /* the session ends: nothing after this frame is read */

static int serve_read_req(FILE *in, ServeReq *q, char *verb, size_t verb_size) {
    memset(q, 0, sizeof(*q));
    if (g53_input_lost) return 0;
    ColiServeCommand c; memset(&c, 0, sizeof c);
    const ColiServeReadResult r = coli_serve_read_command(in, &g53_wire, &c);
    if (r == COLI_SERVE_READ_EOF) return 0;
    uint64_t id = 0;
    const int numeric = coli_serve_parse_u64(c.id, &id);
    q->id = numeric ? (unsigned long long)id : 0;
    const int framed = c.kind == COLI_SERVE_COMMAND_SUBMIT || c.kind == COLI_SERVE_COMMAND_IMAGE;
    if (r == COLI_SERVE_READ_BAD_FRAME || r == COLI_SERVE_READ_NOMEM ||
        (r == COLI_SERVE_READ_BAD_REQUEST && (framed || c.kind == COLI_SERVE_COMMAND_DECIDE)) ||
        (r == COLI_SERVE_READ_OK && framed && !numeric) ||
        (r == COLI_SERVE_READ_OK && c.kind == COLI_SERVE_COMMAND_SUBMIT && c.payload_bytes > GLM53_MAX_PROMPT_BYTES)) {
        coli_serve_command_dispose(&c);
        g53_input_lost = 1;
        snprintf(verb, verb_size, "BAD_FRAME");
        return 1;
    }
    if (r != COLI_SERVE_READ_OK || !numeric) { coli_serve_command_dispose(&c); snprintf(verb, verb_size, "?"); return 1; }
    switch (c.kind) {
    case COLI_SERVE_COMMAND_STOP: snprintf(verb, verb_size, "STOP"); return 1;
    case COLI_SERVE_COMMAND_CANCEL: snprintf(verb, verb_size, "CANCEL"); return 1;
    case COLI_SERVE_COMMAND_IMAGE:
        pending_clear();
        g_pending.id = q->id;
        g_pending.bytes = (size_t)c.payload_bytes;
        g_pending.grid_h = c.grid_h;
        g_pending.grid_w = c.grid_w;
        g_pending.patches = (float *)coli_serve_command_take_payload(&c);
        snprintf(verb, verb_size, "IMAGE");
        return 1;
    case COLI_SERVE_COMMAND_SUBMIT:
        q->slot = c.slot; q->max_tokens = c.max_tokens; q->temp = c.temperature; q->top_p = c.top_p;
        q->logprobs = c.logprobs; q->pin = c.pin;
        q->has_seed = c.has_seed; q->rng = c.has_seed ? coli_rng_seed(c.seed) : 0;
        q->plen = (int)c.payload_bytes;
        q->payload = (char *)coli_serve_command_take_payload(&c);
        snprintf(verb, verb_size, "SUBMIT");
        return 1;
    default:
        coli_serve_command_dispose(&c);
        snprintf(verb, verb_size, "?");
        return 1;
    }
}

/* Cosa ha chiesto il gateway mentre il turno girava: niente, un abort del
 * client, o uno stop del template. Vedi serve_cancel_pending per il perche'
 * CANCEL e STOP non possono condividere un esito. */
enum { SERVE_CTL_NONE = 0, SERVE_CTL_CANCEL = 1, SERVE_CTL_STOP = 2 };

/* Un CANCEL per la richiesta in corso, visto SENZA bloccarsi (#1332).
 *
 * Prima serve_read_req era l'unico posto che leggeva un CANCEL, e serve_loop
 * la chiama solo fra una richiesta e l'altra: quando il comando arrivava, il
 * turno che doveva fermare era gia' finito, e la riga qui sotto lo diceva pure
 * ("un CANCEL arriva sempre per una che non e' piu' in volo"). Il gateway
 * intanto manda CANCEL e aspetta l'ack tenendo l'ammissione dello scheduler,
 * quindi un client che si disconnette non libera niente: si aspetta comunque la
 * fine del turno, e le richieste successive restano in coda dietro a una
 * generazione che nessuno vuole piu'. Su un n_new lungo o su un modello che
 * entra in loop di ripetizione non restava che uccidere il processo.
 *
 * Ritorna cosa ha chiesto il gateway: SERVE_CTL_NONE, SERVE_CTL_CANCEL, o
 * SERVE_CTL_STOP. Si legge il frame intero con serve_read_req, non una riga: il
 * SUBMIT porta il payload a byte contati, e consumarne solo l'header
 * lascerebbe i byte del prompt nello stream, disallineando tutto quello che
 * segue.
 *
 * CANCEL e STOP NON sono la stessa cosa e non possono finire nello stesso
 * posto. CANCEL e' un client che se n'e' andato: si aborta e si risponde
 * ERROR <id> CANCELLED. STOP e' un template di stop che ha combaciato -- la
 * risposta e' completa e va consegnata -- e il protocollo dice testualmente
 * "STOP ends generation through the normal successful DONE path. Statistics,
 * usage history, and KV state are persisted". Il gateway la aspetta: dopo aver
 * mandato STOP consuma i frame fino al DONE e lo tratta come riuscito
 * (openai_server.py alza ClientCancelled solo se aveva mandato CANCEL). Se
 * arrivano tutti e due nello stesso giro vince il CANCEL: il client non c'e'
 * piu' e il DONE non lo consegnerebbe a nessuno.
 *
 * Un SUBMIT non puo' legalmente arrivare mentre lo slot e' occupato -- il
 * gateway serve una richiesta per volta e aspetta il DONE -- ma se arriva non
 * lo si tiene in coda: si risponde SLOT_BUSY, il codice che il protocollo
 * documenta e che colibri.c usa sul suo mux, cosi' il thread del gateway
 * fallisce subito invece di aspettare una pipa che nessuno legge. IMAGE resta
 * in g_pending per il SUBMIT che lo nomina.
 *
 * Un CANCEL per un id che non conosciamo risponde NOT_FOUND, che e' il codice
 * che il protocollo gli da'. Uno STOP per un id che non conosciamo si ignora,
 * come fa gia' serve_loop: li' non c'e' niente da consegnare e nessuno che
 * aspetti.
 *
 * Non legge MAI se stdin non e' pronto: una fgets bloccante qui fermerebbe la
 * generazione in attesa di un comando che potrebbe non arrivare mai -- un
 * guasto peggiore di quello che questa funzione cura. */
/* ---- several conversations at once (KV_SLOTS > 1, serve_mux) ------------------------------------
 * A turn a slot: each runs in its own slot's session, a decode step of each running turn in turn (g53_turn_step),
 * so every conversation moves on together (none waits for another's last token); a new request's prompt runs when
 * it is read, between two rounds. The CPU, the Vulkan and the CUDA chains run each step as a lone conversation's
 * (the chains keep every conversation's state on the device where they have places, glm53_chain.h,
 * glm53_cuchain.h). GLM53_MUX=0: one request at a time over the slots, as before. */
typedef struct { ServeReq q; PendingImage img; int queued, stop; } G53MuxWait;
static struct G53TurnSlot { int active; } g_g53_mux_on[GLM53_MAX_SLOTS];
static G53MuxWait g_g53_mux_wait[GLM53_MAX_SLOTS];
static void *g_g53_mux_turns;                  /* G53Turn[g_n_slots] (the struct is defined with serve_one) */
static unsigned long long g_g53_mux_rounds, g_g53_mux_rows;
static int g53_mux_ctl_of(unsigned long long id, int **ctl);   /* the running turn's control word, 0: none */
/* a command read while turns run: a SUBMIT waits for its slot, a CANCEL or STOP reaches its turn wherever it is */
static void g53_mux_take(ServeReq *n, const char *verb) {
    if (!strcmp(verb, "SUBMIT")) {
        if (n->slot < 0 || n->slot >= g_n_slots) { serve_line("ERROR %llu BAD_REQUEST\n", n->id); free(n->payload); return; }
        G53MuxWait *w = &g_g53_mux_wait[n->slot];
        if (w->queued || g_g53_mux_on[n->slot].active) {   /* one request a slot at a time, as the protocol says */
            serve_line("ERROR %llu SLOT_BUSY\n", n->id); free(n->payload); return;
        }
        w->q = *n; w->queued = 1; w->stop = 0;
        memset(&w->img, 0, sizeof w->img);
        if (g_pending.patches && g_pending.id == n->id) { w->img = g_pending; g_pending.patches = NULL; g_pending.id = 0; }
        return;
    }
    if (!strcmp(verb, "CANCEL") || !strcmp(verb, "STOP")) {
        const int cancel = !strcmp(verb, "CANCEL");
        int *ctl = NULL;
        if (g53_mux_ctl_of(n->id, &ctl)) {
            if (cancel) *ctl = SERVE_CTL_CANCEL;
            else if (*ctl != SERVE_CTL_CANCEL) *ctl = SERVE_CTL_STOP;
            return;
        }
        for (int k = 0; k < g_n_slots; k++) {   /* read, not started: a CANCEL ends it here, a STOP after its prompt */
            G53MuxWait *w = &g_g53_mux_wait[k];
            if (!w->queued || w->q.id != n->id) continue;
            if (!cancel) { w->stop = 1; return; }   /* as alone: the prompt runs, the first decode step stops it */
            serve_line("ERROR %llu CANCELLED\n", n->id);
            free(w->q.payload); free(w->img.patches); memset(w, 0, sizeof *w);
            return;
        }
        if (cancel) serve_line("ERROR %llu NOT_FOUND\n", n->id);
        return;
    }
    if (!strcmp(verb, "BAD_FRAME")) serve_line("ERROR %llu BAD_FRAME\n", n->id);
    /* IMAGE: in g_pending for the SUBMIT that names it */
}
static int serve_cancel_read(FILE *in, FILE *out, int (*ready)(void), unsigned long long id, int *input_eof) {
    if (g_g53_mux) {   /* several turns: every command to its own, and this one's control word as it stands */
        while (ready()) {
            ServeReq n; char verb[16];
            if (!serve_read_req(in, &n, verb, sizeof(verb))) { *input_eof = 1; break; }
            g53_mux_take(&n, verb);
        }
        int *ctl = NULL;
        return g53_mux_ctl_of(id, &ctl) ? *ctl : SERVE_CTL_NONE;
    }
    int cancelled = 0, stopped = 0;
    while (ready()) {
        ServeReq n; char verb[16];
        if (!serve_read_req(in, &n, verb, sizeof(verb))) { *input_eof = 1; break; }
        if (!strcmp(verb, "CANCEL")) {
            if (n.id == id) cancelled = 1;
            else { fprintf(out, "ERROR %llu NOT_FOUND\n", n.id); fflush(out); }
        } else if (!strcmp(verb, "STOP")) {
            if (n.id == id) stopped = 1;
        } else if (!strcmp(verb, "SUBMIT")) {
            fprintf(out, "ERROR %llu SLOT_BUSY\n", n.id); fflush(out);
            free(n.payload);
        } else if (!strcmp(verb, "BAD_FRAME")) {
            fprintf(out, "ERROR %llu BAD_FRAME\n", n.id); fflush(out);
        }
        /* IMAGE non risponde niente, come nel ciclo principale. */
    }
    if (cancelled) return SERVE_CTL_CANCEL;
    return stopped ? SERVE_CTL_STOP : SERVE_CTL_NONE;
}
static int serve_cancel_pending(unsigned long long id, int *input_eof) {
    return serve_cancel_read(stdin, stdout, coli_serve_stdin_ready, id, input_eof);
}

/* La stessa guardata, fra un pezzo di prefill e l'altro.
 *
 * Senza, un client che se ne va a meta' di un prompt lungo lascia il motore a
 * macinarlo fino in fondo per nessuno: misurato su una macchina di prova, un
 * prompt di 281 token disconnesso a 20 s ha tenuto il motore fino a 211.7 s.
 * Si ferma solo un CANCEL. Uno STOP si ricorda e decide al primo passo di
 * decodifica, come avrebbe fatto arrivando li'; un CANCEL dopo vince lo
 * stesso. EOF non ferma niente, e da li' non si legge piu'. */
typedef struct { unsigned long long id; int *ctl, *input_eof; } PrefillWatch;

static int prefill_should_halt(void *arg) {
    PrefillWatch *w = (PrefillWatch *)arg;
    if (*w->input_eof) return 0;
    const int seen = serve_cancel_pending(w->id, w->input_eof);
    if (seen != SERVE_CTL_NONE && *w->ctl != SERVE_CTL_CANCEL) *w->ctl = seen;
    return *w->ctl == SERVE_CTL_CANCEL;
}

/* ---- every prompt read, kept by content for later requests (prefix_store.h) -----------------
 * The KDA recurrence cannot be wound back: a slot resumes only from the end of what it holds (or a
 * pin of its own, whose rows must still be in the slot), so an agent's new conversation on the same
 * system prompt and tools read its whole prompt again, and so did a conversation back after another
 * took its slot or sent to another slot. The store keeps the full-attention layers' MLA latents and
 * indexer keys and gates in blocks named by their tokens, shared by every prompt that starts with
 * them, and checkpoints of the KDA layers' states and convolution windows where a prompt's messages
 * start (<|system|>, <|user|>, <|assistant|>, <|observation|>) and where a turn ends. A request takes
 * the deepest checkpoint its prompt starts with when it reaches further than its slot, in a fresh
 * session (the chains take it from the host). COLI_PREFIX_STORE=0 off; COLI_PREFIX_STORE_MB,
 * COLI_PREFIX_STORE_BLOCK as on qwen36. Not for a picture's prompt or a read-out (logprobs). */
#include "prefix_store.h"
static ColiPrefixStore g_glm_ps;
static int g_glm_ps_init;
static int glm53_ps_on(void) {
    if (!g_glm_ps_init) { g_glm_ps_init = 1; coli_ps_init_env(&g_glm_ps, 0, compat_mem_available_gb() * 1024.0); }
    return g_glm_ps.on;
}
/* the store's budget, decided when the engine plans its RAM: a tier's host pool leaves it (ram_later) */
static size_t glm53_ps_plan(void) { glm53_ps_on(); return g_glm_ps.on ? g_glm_ps.budget : 0; }
/* the full-attention layers' MLA latents, indexer keys and gates, by position; s NULL: the layout
 * alone (a session's rows, no rows to copy) */
static int glm53_ps_parts(const GModel *m, const GSession *s, ColiPsPart *parts) {
    const Cfg *c = &m->c; int n = 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (!c->is_full[i]) continue;
        const GLayerState *st = s ? &s->layer[i] : NULL;
        const int cap = s ? s->cap : g_slot_context;
        parts[n++] = (ColiPsPart){st ? st->latent : NULL, (size_t)c->kv_lora * sizeof(float), cap, 1, 0, 1};
        parts[n++] = (ColiPsPart){st ? st->ikeys : NULL, (size_t)c->index_hd * sizeof(float), cap, 1, 0, 1};
        parts[n++] = (ColiPsPart){st ? st->igates : NULL, (size_t)c->index_hd * sizeof(float), cap, 1, 0, 1};
    }
    return n;
}
/* ids[0, P) as session s holds them now, with its KDA state (the chains' newest first) */
static void glm53_ps_save(const GModel *m, const GSession *s, const int *ids, int P) {
    if (!glm53_ps_on() || !s || P < g_glm_ps.B || s->filled != P) return;
    ColiPsPart *parts = (ColiPsPart *)malloc((size_t)3 * m->c.n_layers * sizeof *parts + 1);
    if (!parts) return;
    const int np = glm53_ps_parts(m, s, parts);
    Glm53PinState *st = NULL;
    if (glm53_state_capture(m, &st, s)) {
        const Cfg *c = &m->c;
        size_t sb = sizeof *st;
        for (int i = 0; i < c->n_layers; i++)
            if (!c->is_full[i] && st->state[i])
                sb += ((size_t)c->kda_heads * c->kda_hd * c->kda_hd + (size_t)3 * c->kda_proj * c->conv_k) * sizeof(float);
        coli_ps_save(&g_glm_ps, ids, P, parts, np, st, sb, glm53_pin_state_free, compat_mem_available_gb() * 1024.0);
    } else glm53_pin_state_free(st);
    free(parts);
}
/* The deepest prefix the store holds of ids[0, n), when it reaches past `held` positions: the slot
 * starts over on a fresh session that the rows and the state go into (its pins go, as a prompt the
 * slot does not hold drops them). The positions the slot now holds; 0 when nothing. */
static int glm53_ps_take(GModel *m, KVSlot *slot, const int *ids, const uint64_t *keys, int n, int held) {
    if (!glm53_ps_on() || n < 2) return 0;
    ColiPsPart *parts = (ColiPsPart *)malloc((size_t)3 * m->c.n_layers * sizeof *parts + 1);
    if (!parts) return 0;
    int nparts = glm53_ps_parts(m, NULL, parts);
    if (!coli_ps_layout(&g_glm_ps, parts, nparts)) { free(parts); return 0; }
    ColiPsHit h;
    const int P = coli_ps_lookup(&g_glm_ps, ids, n, n - 1, 1, &h);
    const Glm53PinState *st = P > 0 && h.ck >= 0 ? (const Glm53PinState *)g_glm_ps.ck[h.ck].state : NULL;
    if (P <= held + coli_ps_min_gain(&g_glm_ps) || !st || st->n_layers != m->c.n_layers || P >= g_slot_context) {
        coli_ps_hit_free(&h); free(parts); return 0;
    }
    slot_reset(m, slot);
    slot->session = session_open(m, g_slot_context);
    nparts = glm53_ps_parts(m, slot->session, parts);
    coli_ps_load(&g_glm_ps, &h, parts, nparts);
    free(parts);
    glm53_state_restore(m, st, slot->session);
    slot->session->filled = P;
    slot_remember(slot, ids, keys, P);
    if (getenv("COLI_PREFIX_LOG")) {
        fprintf(stderr, "[PREFIX] %d of %d prompt tokens from the store (%d blocks of %d and a checkpoint; the slot held %d)\n",
                P, n, h.depth, g_glm_ps.B, held);
        fflush(stderr);
    }
    coli_ps_hit_free(&h);
    return P;
}
/* where a prompt read from `from` keeps checkpoints (coli_ps_marks): where its messages start */
static int glm53_ps_marks(const Tok *T, const int *ids, int np, int from, int *marks) {
    static int opens[4], nopen = -1;
    if (nopen < 0) {
        static const char *names[] = {"<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"};
        nopen = 0;
        for (size_t o = 0; o < sizeof names / sizeof *names; o++)
            for (int k = 0; k < T->nsp; k++)
                if (T->sp[k].len == (int)strlen(names[o]) && !memcmp(T->sp[k].str, names[o], (size_t)T->sp[k].len)) { opens[nopen++] = T->sp[k].id; break; }
    }
    if (!nopen || !glm53_ps_on()) return 0;
    return coli_ps_marks(ids, np, from, g_glm_ps.B, opens, nopen, marks);
}

/* Genera per una richiesta e chiude col suo DONE.
 *
 * Ritorna -1 se stdin ha raggiunto EOF durante il turno, 0 altrimenti: il turno
 * e' comunque finito e il suo DONE e' gia' partito, ma serve_loop deve sapere
 * che dopo non c'e' piu' un gateway a cui rispondere e puo' uscire. */
/* A turn of serve_one as data (g53_turn_start, _step, _finish): the single serve runs one start to finish, the
 * multiplexed one (KV_SLOTS > 1, serve_mux) a step of each running turn in turn */
typedef struct {
    ServeReq q;
    KVSlot *slot;
    GSession *session;
    int room, total, prompt_tokens, image_here, emitted, limited, budget, cached, common, shared, plain, pinned;
    int n_vision, n_new, reused, rows, ctl, input_eof, keep_blank, in_blank, step;
    /* the MTP head's drafts the main model verified in logits' rows 1..ndraft (rows ndraft + 1, the verify's first row at
     * vstart); cur: the row the next pick reads, the drafts before it taken */
    int draft[2], ndraft, cur, vstart;
    unsigned long long s_drafts, s_accepted; double s_tdraft;
    int *sequence; uint64_t *keys; float *resume, *vision, *vision_new, *logits;
    double started, decode0, s_attn, s_ffn, s_disk, s_head; uint64_t s_fw; long s_hits, s_miss;   /* decode0: tok_s's clock */
    const char *why, *rewind_setting;
} G53Turn;
/* may this step draft: the head on, one turn at a time (KV_SLOTS > 1 interleaves sessions on the chain's copies), the
 * whole model here, not the Vulkan chain (no copies there), no GLM53_REWIND snapshot, the hidden of position filled - 1
 * at hand, room for two rows */
static int g53_mtp_ready(const GModel *m, const G53Turn *t) {
    const GSession *s = t->session;
    if (!m->mtp.on || g_g53_mux || t->keep_blank || m->layer_begin != 0 || m->layer_end != m->c.n_layers) return 0;
    if (s->mtp_cpu && !m->mtp.cpu_ok) return 0;
#ifdef COLI_VULKAN
    if (g_vk_chain) return 0;
#endif
    return s->hrow_n > 0 && s->hrow_pos + s->hrow_n == s->filled && s->filled + 3 <= s->cap;
}
/* `next` at position p = filled: the head's draft of p + 1 from the pairs it lacks, a second of p + 2 where the head is
 * sure of the first (on the CUDA chain: its block run again on its own draft and output), then the main model's rows for
 * next and the drafts; NULL = no draft this step (the caller feeds next alone) */
static float *g53_mtp_verify(GModel *m, G53Turn *t, int next) {
    GSession *s = t->session;
    const int p = s->filled, D = m->c.hidden;
    if (s->mtp_from < 0 || s->mtp_done < s->hrow_pos || s->mtp_done > p - 1 + 1 || s->mtp_from > s->mtp_done)
        s->mtp_from = s->mtp_done = s->hrow_pos;   /* a turn's first step, or pairs whose hidden is gone: a new window */
    const double t0 = now_s();
    int d = -1;
    float prob = 0.f;
    for (int tries = 0; tries < 2; tries++) {
        const int rows = p - s->mtp_done;
        if (rows < 1 || rows > 3) { s->mtp_from = s->mtp_done = p; return NULL; }
        int tok[3];
        for (int r = 0; r < rows; r++) tok[r] = t->sequence[s->mtp_done + r + 1];
        const float *h = s->hrow + (size_t)(s->mtp_done - s->hrow_pos) * D;
#ifndef COLI_CUDA
        s->mtp_cpu = 1;
#else
        if (!s->mtp_cpu) {   /* the CUDA chain's head (its rows from the window's first at 0) */
            d = g53u_mtp_draft(m, s, h, tok, rows, s->mtp_done - s->mtp_from, &prob);
            if (d >= 0) break;
            s->mtp_from = s->mtp_done = s->hrow_pos;   /* its rows gone, or the CPU's head from here on: a new window */
            if (d == -1) s->mtp_cpu = 1;
            continue;
        }
#endif
        if (!m->mtp.cpu_ok) { m->mtp.t_draft += now_s() - t0; return NULL; }   /* no CUDA chain head: no drafts by default */
        d = g53_mtp_run(m, s, h, tok, rows, s->mtp_done);
        break;
    }
    s->mtp_done = p;
    (void)prob;
    if (d < 0) { m->mtp.t_draft += now_s() - t0; return NULL; }
    int toks[3] = {next, d, -1}, nd = 1;
#ifdef COLI_CUDA
    if (!s->mtp_cpu && prob >= m->mtp.p2 && p + 3 <= s->cap) {   /* the head again, on its own draft and output */
        const int d1[1] = {d};
        const int d2 = g53u_mtp_draft(m, s, NULL, d1, 1, p - s->mtp_from, NULL);
        if (d2 >= 0) { toks[2] = d2; nd = 2; }
    }
#endif
    m->mtp.t_draft += now_s() - t0;
    s->keep = p + 1; s->keep_cpu = 0;
    const double tv = now_s();
    float *fed = forward_span(m, s, toks, nd + 1, NULL, 0);
    m->mtp.t_part[4] += now_s() - tv;
    s->keep = 0;
    if (!fed) return NULL;
    m->mtp.verifies++;
    t->draft[0] = toks[1]; t->draft[1] = toks[2]; t->ndraft = nd; t->cur = 0; t->vstart = p;
    return fed;
}
/* the turn ends with drafts pending (row cur's pick not made): the session back to that row, its logits the tail's */
static void g53_mtp_settle(GModel *m, G53Turn *t) {
    if (t->ndraft <= 0) return;
    g53_mtp_rollback(m, t->session, t->vstart, t->cur);
    if (t->cur) memmove(t->logits, t->logits + (size_t)t->cur * m->c.vocab, (size_t)m->c.vocab * sizeof(float));
    t->rows = 1; t->ndraft = 0; t->cur = 0;
}
static int g53_turn_start(GModel *m, Tok *tokenizer, ServeReq *q0, G53Turn *t) {
    memset(t, 0, sizeof *t);
    t->q = *q0;
    ServeReq *q = &t->q;
    if (!q->plen) { serve_line("ERROR %llu EMPTY_PROMPT\n", q->id); return 0; }
#ifdef COLI_VULKAN
    g53c_retry();   /* a chain that stopped with the device alive comes back (vkc_chain_retry) */
#endif
    g_temp = q->temp; g_topp = q->top_p > 0.0f ? q->top_p : 1.0f;

    if (q->slot < 0 || q->slot >= g_n_slots) {
        serve_line("ERROR %llu BAD_REQUEST\n", q->id);
        return 0;
    }
    t->slot = &g_slots[q->slot];
    t->room = g_slot_context;
    t->sequence = malloc((size_t)t->room * sizeof(int));
    if (!t->sequence) { serve_line("ERROR %llu BAD_REQUEST\n", q->id); return 0; }
    t->total = tok_encode(tokenizer, q->payload, q->plen, t->sequence, t->room);
    t->prompt_tokens = t->total;
    if (!t->total) {
        free(t->sequence);
        serve_line("ERROR %llu EMPTY_PROMPT\n", q->id);
        return 0;
    }
    if (t->total >= t->room) {
        /* The gateway turns CONTEXT_EXCEEDED into a 400 context_length_exceeded;
         * BAD_REQUEST reads as an engine fault, a 500 the client cannot act on.
         * tok_encode stops at `room`, so prompt_tokens is a lower bound. */
        free(t->sequence);
        serve_line("ERROR %llu CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d\n",
                   q->id, t->total, q->max_tokens, t->room);
        return 0;
    }
    /* L'immagine annunciata per QUESTA richiesta, se c'e'. Entra nel
     * confronto del riuso, non lo annulla: sui segnaposto la chiave della
     * posizione e' l'impronta dei byte arrivati (kv_image_key.h), cosi' due
     * foto diverse con gli stessi id non concordano su nessuna posizione
     * immagine, e la stessa foto rimandata concorda su tutte. */
    t->image_here = g_pending.patches && g_pending.id == q->id;
    if (t->image_here && !m->has_vision) {
        pending_clear();
        free(t->sequence);
        serve_line("ERROR %llu BAD_REQUEST\n", q->id);
        return 0;
    }
    t->keys = malloc((size_t)t->room * sizeof(uint64_t));
    if (!t->keys) { free(t->sequence); serve_line("ERROR %llu BAD_REQUEST\n", q->id); return 0; }
    kv_keys_build(t->keys, t->sequence, t->total, m->c.image_token,
                  t->image_here ? kv_image_key(kv_image_hash(g_pending.patches, g_pending.bytes,
                                                          g_pending.grid_h, g_pending.grid_w))
                             : KV_IMAGE_KEY_NONE);

    /* Validation is complete. Let the gateway commit streaming headers and
     * send keepalives before prefix restoration or a potentially long prefill. */
    serve_line("ACCEPT %llu %d\n", q->id, t->prompt_tokens);
    t->started = now_s();
    t->s_attn = m->t_attn; t->s_ffn = m->t_ffn; t->s_disk = m->t_disk; t->s_head = m->t_head;
    t->s_fw = m->forwards; t->s_hits = m->hits; t->s_miss = m->miss;
    t->emitted = 0; t->limited = 0;
    /* 0 con logprobs>0 = "leggi e fermati" (modalita jev), non un default da
     * riempire: e' cosi che un menu chiuso non paga un passo di decodifica per
     * ogni opzione. Senza logprobs il comportamento e quello di prima. */
    t->budget = q->max_tokens > 0 ? q->max_tokens
                     : (q->logprobs > 0 ? 0 : 256);

    /* Quanto di questo prompt e' gia' nella sessione.
     *
     * Il numero che conta e' `filled`, non quanti token lo slot ricorda: sono
     * diversi, perche' l'ultimo token generato viene emesso al client ma non
     * rimacinato, quindi resta nella storia e non nella cache. Riprendere da un
     * punto che la sessione non ha davvero raggiunto darebbe al modello un
     * contesto sfasato di un token, che e' esattamente il tipo di errore che
     * non fa rumore.
     *
     * Si riusa solo se il prompt nuovo concorda su TUTTE le posizioni in cache
     * e ne ha almeno una in piu': lo stato ricorrente dei layer KDA non si
     * riavvolge, quindi una divergenza a meta' cache obbliga a rifare. */
    t->cached = t->slot->session ? t->slot->session->filled : 0;
    t->common = slot_shared(t->slot, t->keys, t->total);
    t->shared = 0;
    if (t->cached > 0 && t->cached < t->total && t->common >= t->cached)
        t->shared = t->cached;
    /* Perche' il riuso e' andato com'e' andato, per la riga REUSE: "0 riusati"
     * da solo non distingue un prompt che diverge (un token perso, uno spazio
     * tolto dal gateway) da uno identico alla cache, che fallisce solo perche'
     * non resta nessun token da macinare. */
    t->why = t->cached == 0                        ? "cold"
                    : t->total <= t->cached && t->common == t->total ? (t->total == t->cached ? "equal" : "shorter")
                    : t->common < t->cached                    ? "diverged"
                    :                                      "extend";
    /* Riprendere il turno appena finito senza macinare niente: il prompt e'
     * la sua storia esatta (tail) o la sua storia fino all'inizio dell'ultima
     * corsa di spazi (blank). Tutti e due valgono solo col turno subito
     * prima, e il controllo sugli id e' contro la storia dello slot, cioe'
     * contro quello che le righe tengono davvero. Non con un'immagine (gli
     * id non la descrivono) e non con logprobs: la lettura ECHO vuole
     * macinare le posizioni che riporta. Si decide prima della fotografia,
     * che cambierebbe lo stato sotto. */
    t->resume = NULL;
    t->plain = !t->image_here && q->logprobs == 0;
    if (t->plain && t->cached > 0 && t->common == t->total) {
        if (t->total == t->cached && t->slot->tail_logit && t->slot->tail_len == t->cached) {
            t->resume = t->slot->tail_logit;
            t->slot->tail_logit = NULL;
        } else if (t->slot->blank && t->slot->blank_len == t->total && t->total < t->cached &&
                   (t->resume = malloc((size_t)m->c.vocab * sizeof(float)))) {
            memcpy(t->resume, t->slot->blank_logit, (size_t)m->c.vocab * sizeof(float));
            glm53_state_restore(m, t->slot->blank, t->slot->session);
            t->slot->session->filled = t->total;
        }
        if (t->resume) t->shared = t->total;
    }
    t->slot->tail_len = 0;
    t->slot->blank_len = 0;
    /* Preserve a valid plain-text live extension. Logprob/image requests
     * retain the pin predictor and key-validation behavior. */
    t->pinned = t->resume ? 0 : slot_pin_for_request(m, t->slot, t->sequence, t->total,
                                                  t->common, t->shared, !t->plain);
    if (t->pinned > 0) { t->shared = t->pinned; t->why = "pin"; }
    /* the prompt the store holds further than the slot does: another conversation's on the same
     * system prompt, this one's before another took the slot or on another slot (glm53_ps_take) */
    if (t->plain && !t->resume) {
        const int got = glm53_ps_take(m, t->slot, t->sequence, t->keys, t->total, t->shared);
        if (got) { t->shared = got; t->pinned = 0; t->why = "store"; }
    }
    if (t->shared <= 0) {
        slot_reset(m, t->slot);
        t->slot->session = session_open(m, t->room);
        t->shared = 0;
    }
    /* Gli embedding della torre. I segnaposto dentro il prefisso riusato sono
     * gia' stati macinati con QUESTA foto -- e' la chiave a dirlo -- quindi
     * alla torre si chiedono solo le posizioni nuove; se il prefisso le copre
     * tutte, la torre non gira. Un prefisso che tiene piu' posizioni immagine
     * di quante la torre ne produca per questa griglia non descrive questa
     * foto: si riparte da capo, come prima di questa chiave. */
    t->vision = NULL; t->vision_new = NULL;
    t->n_vision = 0; t->n_new = 0;
    if (t->image_here) {
        int held = kv_keys_images(t->keys, t->shared);
        const int wanted = kv_keys_images(t->keys, t->total);
        if (!(wanted > 0 && held == wanted)) {
            t->vision = vision_encode(m, g_pending.patches, g_pending.grid_h,
                                   g_pending.grid_w, &t->n_vision);
            if (held > t->n_vision) {
                t->why = "image";
                slot_reset(m, t->slot);
                t->slot->session = session_open(m, t->room);
                t->shared = 0;
                held = 0;
            }
            t->vision_new = t->vision + (size_t)held * m->vision.config.out_hidden;
            t->n_new = t->n_vision - held;
        }
        pending_clear();
    }

    t->reused = t->shared;
    g_echo_k = q->logprobs; g_echo_id = q->logprobs > 0 ? q->id : 0;
    g_echo_tok = tokenizer; g_echo_base = t->shared;
    {   /* i logit dello scatto rimesso: predicono il primo token fresco */
        int ps = coli_pin_best(&t->slot->pins, t->sequence, t->total);
        g_echo_pin_logit = (t->pinned > 0 && t->shared == t->pinned && ps >= 0)
                           ? t->slot->pins.slot[ps].logit : NULL;
    }
    t->rows = 1; t->ctl = SERVE_CTL_NONE; t->input_eof = 0;
    PrefillWatch watch = { q->id, &t->ctl, &t->input_eof };
    t->logits = t->resume;
    if (!t->resume) {
        int at = t->shared, halted = 0;
        if (t->plain) {   /* in pieces where its messages start, the state there kept for later requests */
            int marks[2], nm = glm53_ps_marks(tokenizer, t->sequence, t->total, t->shared, marks);
            for (int k = 0; k < nm && !halted; k++) {
                float *lo = forward_prefill(m, t->slot->session, t->sequence + at, marks[k] - at, NULL, 0, 0,
                                            prefill_should_halt, &watch);
                if (!lo) { halted = 1; break; }
                free(lo);
                at = marks[k];
                glm53_ps_save(m, t->slot->session, t->sequence, at);
            }
        }
        if (!halted)
            t->logits = forward_prefill(m, t->slot->session, t->sequence + at,
                                     t->total - at, t->vision_new, t->n_new, 0,
                                     prefill_should_halt, &watch);
    }
    g_echo_k = 0; g_echo_id = 0;   /* la lettura riguarda il prefill, non la decodifica */
    /* Interrotto a meta' prefill: la sessione ha macinato solo `filled` token,
     * e da qui in poi `total` dice quello, cosi' la storia che slot_remember
     * scrive sotto e la riga CANCEL descrivono la cache vera. Un nuovo tentativo
     * dello stesso prompt ne e' allora un'estensione stretta e riusa il pezzo
     * gia' fatto. Il ciclo sotto esce al primo giro, senza toccare `logits`. */
    if (t->ctl == SERVE_CTL_CANCEL)
        t->total = t->slot->session->filled;      /* e niente fotografia di un prompt a meta' */
    else if (q->pin && t->logits &&
        !slot_pin_save(m, t->slot, t->sequence, t->total, t->logits) && getenv("GLM53_VERBOSE"))
        fprintf(stderr, "[PIN] fotografia non riuscita, si riparte da capo ogni volta\n");
    else if (q->pin)
        fprintf(stderr, "[PIN] stato fotografato a %d token\n", t->total);
    t->session = t->slot->session;
    /* GLM53_REWIND=1 accende lo scatto della corsa di spazi, che costa un
     * buffer grande quanto lo stato KDA (~149 MiB, fuori da GLM53_EXPERT_GB)
     * e una sua copia per ogni corsa, non per ogni token. Spento di
     * default: lo pagherebbe ogni risposta, anche di chi non fa mai Continue. */
    t->rewind_setting = getenv("GLM53_REWIND");
    t->keep_blank = q->logprobs == 0 && !t->image_here &&
                           t->rewind_setting && atoi(t->rewind_setting);
    t->in_blank = 0;
    t->step = 0;
    t->decode0 = now_s();
    t->ndraft = 0; t->cur = 0;
    t->session->mtp_from = t->session->mtp_done = -1;   /* the head's rows start with this turn's decode */
    t->s_drafts = m->mtp.drafts; t->s_accepted = m->mtp.accepted; t->s_tdraft = m->mtp.t_draft;
    return 1;
}
static int g53_turn_step(GModel *m, Tok *tokenizer, G53Turn *t) {
    ServeReq *q = &t->q;
    if (t->step >= t->budget) return 0;
    g_temp = q->temp; g_topp = q->top_p > 0.0f ? q->top_p : 1.0f;   /* this turn's (several run at once in serve_mux) */
    /* #1332: una guardata a stdin per token. Il costo e' una select con
     * timeout zero; il guadagno e' che il gateway smette di aspettare un
     * turno che nessuno vuole piu'. In cima al ciclo, non in fondo: qui la
     * sessione ha macinato esattamente `total` token, quindi la storia che
     * slot_remember scrive sotto combacia con quello che la cache contiene
     * davvero (`filled`). */
    /* EOF NON chiude il turno: "EOF on stdin = graceful shutdown: in-flight
     * requests finish first". Serviva solo a smettere di leggere, quindi da
     * li' in poi non si legge piu': con la pipa chiusa
     * coli_serve_stdin_ready resterebbe pronto per sempre, e ogni token
     * pagherebbe una select e una fgets a vuoto. Il turno finisce qui sotto
     * e il DONE parte lo stesso; e' serve_one a dire a serve_loop, col
     * valore di ritorno, che dopo non c'e' piu' nessuno. */
    /* Un CANCEL visto durante il prefill decide qui senza guardare di
     * nuovo. Uno STOP invece si guarda lo stesso: un CANCEL arrivato dopo
     * l'ultima guardata del prefill deve vincere, come vinceva quando
     * arrivavano insieme a questo punto. */
    if (t->ctl != SERVE_CTL_CANCEL && !t->input_eof) {
        const int seen = serve_cancel_pending(q->id, &t->input_eof);
        if (seen != SERVE_CTL_NONE) t->ctl = seen;
    }
    if (t->ctl != SERVE_CTL_NONE) return 0;
    if (t->total >= t->room) { t->limited = 1; return 0; }
    /* a verify's rows (draft >= 0): the first is this pick's; the second the next one's when the pick is the draft */
    const float *row = t->logits + (size_t)(t->ndraft > 0 ? t->cur : t->rows - 1) * m->c.vocab;
    double tk = g53p_on() && t->step ? now_s() : 0;   /* G53_PHASES: the pick, its text out */
    int next = sample_token_rng(row, m->c.vocab, q->has_seed ? &q->rng : NULL);
    char lptail[1024]; lptail[0] = 0;
    if (q->logprobs > 0)
        coli_logprob_tail(lptail, sizeof lptail, row, m->c.vocab, next, q->logprobs);
    /* `logits` resta finche' non ne arriva uno nuovo: a ogni uscita dal
     * ciclo descrive la posizione `filled`, ed e' quello che il turno dopo
     * riprende se il suo prompt e' questa storia esatta. */
    if (is_stop(next)) return 0;
    int accepted = 0;
    if (t->ndraft > 0) {
        m->mtp.drafts++;
        if (next == t->draft[t->cur]) {   /* the session holds it already; the next row is the next pick's */
            accepted = 1; m->mtp.accepted++;
            if (++t->cur == t->ndraft) {   /* every draft taken: the last row's pick has no draft */
                memmove(t->logits, t->logits + (size_t)t->cur * m->c.vocab, (size_t)m->c.vocab * sizeof(float));
                t->rows = 1; t->ndraft = 0; t->cur = 0;
            }
        } else {   /* the rows after this one go */
            g53_mtp_rollback(m, t->session, t->vstart, t->cur);
            t->rows = 1; t->ndraft = 0; t->cur = 0;
        }
    }
    t->keys[t->total] = (uint64_t)(uint32_t)next;
    t->sequence[t->total++] = next;
    t->emitted++;
    char piece[512];
    int written = tok_decode(tokenizer, &next, 1, piece, sizeof(piece) - 1);
    if (q->logprobs > 0) serve_data_lp(q->id, piece, written, lptail);
    else serve_data(q->id, piece, written);
    if (t->step + 1 == t->budget) { t->limited = 1; return 0; }
    /* Il primo token di soli spazi di una corsa: lo stato di adesso e la
     * riga che l'ha scelto sono dove un Continue riprende se il gateway
     * gli toglie la corsa in coda. Solo spazi ASCII: quello che
     * str.rstrip() toglie in piu' (spazi Unicode, o spazi dentro un token
     * con del testo) ritokenizza diverso e si rifa' da capo lo stesso. */
    int blank = written > 0;
    for (int i = 0; i < written && blank; i++)
        blank = piece[i] == ' ' || piece[i] == '\n' || piece[i] == '\t' ||
                piece[i] == '\r' || piece[i] == '\v' || piece[i] == '\f';
    if (t->keep_blank && blank && !t->in_blank) {
        if (!t->slot->blank_logit)
            t->slot->blank_logit = malloc((size_t)m->c.vocab * sizeof(float));
        if (t->slot->blank_logit && glm53_state_capture(m, &t->slot->blank, t->session)) {
            memcpy(t->slot->blank_logit, row, (size_t)m->c.vocab * sizeof(float));
            t->slot->blank_len = t->session->filled;
        }
    }
    t->in_blank = blank;
    if (tk) G53P_MARK(G53P_PICK, tk);
    if (accepted) { t->step++; return 1; }   /* the verify fed it: no forward */
    float *fed = g53_mtp_ready(m, t) ? g53_mtp_verify(m, t, next) : NULL;
    if (fed) { free(t->logits); t->logits = fed; t->rows = t->ndraft + 1; t->step++; return 1; }
    fed = forward_span(m, t->session, &next, 1, NULL, 0);
    free(t->logits);
    t->logits = fed;
    t->rows = 1;
    t->step++;
    return 1;
}
static int g53_turn_finish(GModel *m, Tok *tokenizer, G53Turn *t) {
    ServeReq *q = &t->q;
    (void)tokenizer;
    g53_mtp_settle(m, t);
    if (m->mtp.on && m->mtp.drafts > t->s_drafts) {
        const unsigned long long nd = m->mtp.drafts - t->s_drafts, na = m->mtp.accepted - t->s_accepted;
        fprintf(stderr, "[glm53] MTP turn: %llu drafts, %llu accepted (%.0f%%), %.2f ms a draft on the head\n", nd, na,
                100.0 * na / nd, 1e3 * (m->mtp.t_draft - t->s_tdraft) / nd);
        if (getenv("GLM53_MTP_PROF")) {   /* since the start: eh_proj, attention, MoE, head, a verify's forward, ms each */
            const double v = (double)(m->mtp.verifies ? m->mtp.verifies : 1);
            fprintf(stderr, "[glm53] MTP parts (ms a step): eh %.2f attention %.2f moe %.2f head %.2f verify %.2f\n",
                    1e3 * m->mtp.t_part[0] / v, 1e3 * m->mtp.t_part[1] / v, 1e3 * m->mtp.t_part[2] / v,
                    1e3 * m->mtp.t_part[3] / v, 1e3 * m->mtp.t_part[4] / v);
        }
    }
    free(t->vision);
    /* Il turno dopo riprende da qui se il suo prompt e' questa storia esatta.
     * Dopo un prefill interrotto `logits` e' NULL e non c'e' niente da
     * riprendere: il nuovo tentativo estende quello che e' stato macinato.
     * Non dopo un turno con un'immagine: il controllo del turno dopo e' sugli
     * id, e gli id dei segnaposto non dicono quale immagine ha fatto queste
     * righe. Una richiesta senza IMAGE e con gli stessi id riprenderebbe da
     * embedding che non ha mandato. `image_here`, non `n_vision == 0`: una
     * foto riusata per intero dal prefisso non fa girare la torre, ma il
     * turno resta un turno con immagine. */
    free(t->slot->tail_logit);
    t->slot->tail_logit = t->image_here ? NULL : t->logits;
    t->slot->tail_len = t->slot->tail_logit ? t->session->filled : 0;
    if (!t->slot->tail_logit) free(t->logits);
    t->logits = NULL;
    /* La sessione resta allo slot per il turno dopo, con la sequenza che ha
     * davvero macinato: prompt piu' quello che ha generato. */
    slot_remember(t->slot, t->sequence, t->keys, t->total);
    /* the conversation as the turn left it, for its next turn after another took the slot or on
     * another slot (one of COLI_PARK_MIN tokens at least, 1024 unset) */
    if (t->plain && t->ctl != SERVE_CTL_CANCEL) {
        const char *mn = getenv("COLI_PARK_MIN");
        const int least = mn && atoi(mn) > 0 ? atoi(mn) : 1024;
        if (t->session->filled >= least) glm53_ps_save(m, t->session, t->sequence, t->session->filled);
    }
    /* Quanto prefisso lo slot ha risparmiato.
     *
     * Su STDERR, non nel protocollo. La specifica dice che un server ignora le
     * righe che non conosce, ma questo progetto ha scelto il contrario apposta
     * e lo mette per iscritto in un test: una riga sconosciuta uccide il
     * dispatcher, cosi' un motore non puo' parlare a un server che non lo
     * capisce. La regola vera e' quella del test, non quella del documento.
     *
     * E dietro GLM53_VERBOSE, perche' `coli chat` eredita lo stderr del server:
     * senza guardia questa riga compare a schermo dopo ogni risposta, sotto gli
     * occhi di chi voleva solo la risposta.
     *
     * REUSE <id> <riusati> <prompt> <in cache> <in comune> <perche'>: i primi
     * tre campi sono quelli di sempre, gli altri dicono perche' il riuso non
     * e' scattato (cold, equal, shorter, diverged, extend, pin, image).
     * <in comune> si ferma a <in cache>: dopo un limite di token la storia
     * dello slot ha un token in piu' di quelli macinati, e contarlo farebbe
     * leggere "combacia piu' di quanto c'e' in cache".
     *
     * Prima del ramo del CANCEL, non dopo: anche un turno interrotto ha
     * riusato (o no) il suo prefisso, e un turno che non lascia righe non si
     * puo' confrontare con quello che lo riprende. */
    if (getenv("GLM53_VERBOSE"))
        fprintf(stderr, "REUSE %llu %d %d %d %d %s\n", q->id, t->reused, t->prompt_tokens,
                t->cached, t->common < t->cached ? t->common : t->cached, t->why);
    /* Il turno e' stato interrotto: si risponde col frame che il gateway
     * aspetta per rilasciare l'ammissione dello scheduler (openai_server.py
     * accetta ERROR <id> CANCELLED oppure un DONE, ma il DONE direbbe al
     * client che la risposta e' completa, che e' falso). Niente PROF ne'
     * HITS: sono il ritratto di un turno che non e' finito.
     *
     * Lo slot resta com'e': la sessione ha macinato `total` token e la storia
     * scritta sopra e' esattamente quella, quindi il turno dopo puo' ancora
     * riusare il prefisso. Buttarlo costerebbe un prefill intero per punire
     * un client che ha cambiato idea. */
    if (t->ctl == SERVE_CTL_CANCEL) {
        /* Fin dove e' arrivato il motore: il client ne ha ricevuti al massimo
         * `emitted`, e quanti ne mancano si legge solo dal suo lato. Durante il
         * prefill `filled` conta solo il prefisso completato; durante la decodifica
         * filled == prompt + emitted. Un nuovo tentativo riusa la cache solo se
         * il prompt ne contiene tutto il prefisso e almeno un token in piu'. */
        if (getenv("GLM53_VERBOSE"))
            fprintf(stderr, "CANCEL %llu %d %d %d\n", q->id, t->prompt_tokens,
                    t->emitted, t->session->filled);
        /* Un turno con un'immagine interrotto a meta' prefill lascerebbe nella
         * storia solo gli id dei segnaposto, e gli id non dicono quale
         * immagine: una richiesta dopo con gli stessi id e senza IMAGE
         * riuserebbe righe fatte da embedding che non ha mandato. Si butta. */
        if (t->n_vision > 0) slot_reset(m, t->slot);
        serve_line("ERROR %llu CANCELLED\n", q->id);
        free(t->sequence);
        free(t->keys);
        return t->input_eof ? -1 : 0;
    }
    /* ctl == SERVE_CTL_STOP non esce qui: cade nel DONE qui sotto, che e' il
     * "normal successful DONE path" del protocollo, con STAT, PROF e HITS di un
     * turno che il client ha ricevuto per intero. `limited` resta 0 -- non e'
     * stato il limite di token a fermarlo -- e la storia e' gia' stata scritta
     * sopra, quindi lo slot resta quello che e'. */
    const double now = now_s(), elapsed = now - t->started, dec = now - t->decode0;
    const long th = m->hits - t->s_hits, tm = m->miss - t->s_miss;   /* this turn's share, not the process's */
    hits_emit(m);
    {
        const double disk = m->t_disk - t->s_disk, ffn = m->t_ffn - t->s_ffn;
        serve_line("PROF %.3f %d %d %.3f %.3f %.3f %.3f %.3f %llu\n", elapsed,
                   t->prompt_tokens, t->emitted, disk, 0.0, ffn > disk ? ffn - disk : 0.0,
                   m->t_attn - t->s_attn, m->t_head - t->s_head,
                   (unsigned long long)(m->forwards - t->s_fw));
    }
    serve_line("DONE %llu STAT %d %.2f %.1f %.1f %d %d cached=%d\n", q->id, t->emitted,
               dec > 0 ? t->emitted / dec : 0.0,
               th + tm ? 100.0 * th / (double)(th + tm) : 0.0,
               rss_gb(), t->prompt_tokens, t->limited, t->reused);
    if (t->emitted > 0)   /* the turn's disk: the layers' wait for expert reads (fetch-ahead's included), the reads */
        fprintf(stderr, "[glm53] disk: %.2f ms a token waited, %.2f expert reads a token (prompt included)\n",
                1e3 * (m->t_disk - t->s_disk) / t->emitted, (double)(m->miss - t->s_miss) / t->emitted);
    if (t->emitted > 0 && g53p_on()) {   /* G53_PHASES: a decode token's parts, ms (every turn's under KV_SLOTS > 1) */
        static const char *nm[G53P_N] = {"frame", "route", "lookahead", "issue", "cpu", "join", "sum", "tail", "head", "edge", "pick"};
        double all = 0; char line[512]; int o = 0;
        for (int k = 0; k < G53P_N; k++) all += g53p_t[k];
        for (int k = 0; k < G53P_N && o < (int)sizeof line - 40; k++)
            o += snprintf(line + o, sizeof line - o, " %s %.2f", nm[k], 1e3 * g53p_t[k] / t->emitted);
        fprintf(stderr, "[glm53] phases (ms a token):%s; %.2f of %.2f\n", line, 1e3 * all / t->emitted, 1e3 * elapsed / t->emitted);
    }
    memset(g53p_t, 0, sizeof g53p_t);
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
    glm53_vk_report(m, "turn");
    if (g_g53fa_steps && t->emitted > 0) {   /* G53_FETCH_AHEAD: a decode step's misses read during the layer */
        fprintf(stderr, "[glm53] fetch-ahead: %.2f reads a token in %.2f of %d layers, waited %.2f ms a token\n",
                (double)g_g53fa_reads / t->emitted, (double)g_g53fa_steps / t->emitted, m->c.n_layers - m->c.first_dense,
                1e3 * g_g53fa_wait_s / t->emitted);
        g_g53fa_reads = g_g53fa_steps = 0; g_g53fa_wait_s = 0.0;
    }
    if (g_g53la_steps && t->emitted > 0) {   /* G53_LOOKAHEAD: its reads and the ledger's precision this turn */
        fprintf(stderr, "[glm53] look-ahead: %.2f reads a token, %.2f of them used", (double)g_g53la_reads / t->emitted, (double)g_g53la_used / t->emitted);
        if (g_g53_el.on && g_g53_el.scored) {
            fprintf(stderr, " | ledger %.1f%% of %llu predictions chosen | router", 100.0 * (double)g_g53_el.hits / (double)g_g53_el.scored, g_g53_el.scored);
            for (int r = 0; r < g_g53_el.topk; r++) fprintf(stderr, " %.2f", el_p(&g_g53_el, EL_ROUTER, r));
            fprintf(stderr, " | repeat");
            for (int r = 0; r < g_g53_el.topk; r++) fprintf(stderr, " %.2f", el_p(&g_g53_el, EL_REPEAT, r));
            g_g53_el.scored = g_g53_el.hits = g_g53_el.planned = 0;
        }
        fprintf(stderr, "\n");
        g_g53la_reads = g_g53la_used = g_g53la_steps = 0;
    }
#endif
#ifdef COLI_CUDA
    g53u_report();
#endif
#ifdef COLI_VULKAN
    g53c_report();   /* the dense chain's line, when it ran */
#endif
    free(t->sequence);
    free(t->keys);
    return t->input_eof ? -1 : 0;
}
static int serve_one(GModel *m, Tok *tokenizer, ServeReq *q) {
    G53Turn t;
    if (!g53_turn_start(m, tokenizer, q, &t)) return 0;
    while (g53_turn_step(m, tokenizer, &t)) {}
    return g53_turn_finish(m, tokenizer, &t);
}
static int g53_mux_ctl_of(unsigned long long id, int **ctl) {
    G53Turn *t = (G53Turn *)g_g53_mux_turns;
    for (int k = 0; t && k < g_n_slots; k++)
        if (g_g53_mux_on[k].active && t[k].q.id == id) { *ctl = &t[k].ctl; return 1; }
    return 0;
}
/* the multiplexed serve: returns 1 when stdin ended with every turn served */
static int serve_mux(GModel *m, Tok *tokenizer) {
    G53Turn *turns = calloc((size_t)g_n_slots, sizeof *turns);
    if (!turns) { fprintf(stderr, "[serve] out of memory\n"); exit(1); }
    g_g53_mux_turns = turns;
    int input_eof = 0;
    fprintf(stderr, "[glm53] serving %d conversations at once (KV_SLOTS): a decode step of each in turn\n", g_n_slots);
    for (;;) {
#ifdef COLI_VULKAN
        int idle = 1;
        for (int k = 0; k < g_n_slots; k++) idle &= !g_g53_mux_on[k].active;
        if (idle) vkc_restart_if_lost("glm53");   /* a device lost for real: a fresh engine (the gateway) */
#endif
        /* the requests read: each starts (its prompt) in its slot */
        for (int k = 0; k < g_n_slots; k++) {
            G53MuxWait *w = &g_g53_mux_wait[k];
            if (!w->queued || g_g53_mux_on[k].active) continue;
            ServeReq q = w->q;
            PendingImage keep = g_pending;
            const int stop = w->stop;
            g_pending = w->img;
            w->queued = 0; w->stop = 0; memset(&w->img, 0, sizeof w->img);
            g_g53_mux_on[k].active = 1;
            if (!g53_turn_start(m, tokenizer, &q, &turns[k])) { g_g53_mux_on[k].active = 0; free(q.payload); }
            else if (stop && turns[k].ctl != SERVE_CTL_CANCEL) turns[k].ctl = SERVE_CTL_STOP;
            if (g_pending.patches && g_pending.id == q.id) pending_clear();   /* not taken: it was this one's */
            if (!g_pending.patches) g_pending = keep; else free(keep.patches);
            input_eof |= turns[k].input_eof;
        }
        /* a decode step of each running turn */
        int running = 0;
        for (int k = 0; k < g_n_slots; k++) {
            if (!g_g53_mux_on[k].active) continue;
            G53Turn *t = &turns[k];
            if (g53_turn_step(m, tokenizer, t)) { running++; input_eof |= t->input_eof; continue; }
            input_eof |= t->input_eof;
            g53_turn_finish(m, tokenizer, t);
            g_g53_mux_on[k].active = 0;
            free(t->q.payload); t->q.payload = NULL;
            emap_emit(m);
        }
        if (running) { g_g53_mux_rounds++; g_g53_mux_rows += (unsigned long long)running; }
        int queued = 0, active = 0;
        for (int k = 0; k < g_n_slots; k++) { queued += g_g53_mux_wait[k].queued; active += g_g53_mux_on[k].active; }
        if (active || queued) {   /* commands in between, without waiting */
            if (!input_eof) {
                int seen = 0;
                while (coli_serve_stdin_ready()) {
                    ServeReq n; char verb[16];
                    if (!serve_read_req(stdin, &n, verb, sizeof(verb))) { input_eof = 1; break; }
                    g53_mux_take(&n, verb); seen++;
                }
                (void)seen;
            }
            continue;
        }
        if (input_eof) break;   /* stdin over and every turn served */
        ServeReq n; char verb[16];
        if (!serve_read_req(stdin, &n, verb, sizeof(verb))) break;   /* idle: wait for a command */
        g53_mux_take(&n, verb);
    }
    fprintf(stderr, "[glm53] KV_SLOTS=%d: %llu decode steps, %llu rows (%.2f a step: a turn's step each)\n", g_n_slots,
            g_g53_mux_rounds, g_g53_mux_rows, g_g53_mux_rounds ? (double)g_g53_mux_rows / (double)g_g53_mux_rounds : 0.0);
#ifdef COLI_VULKAN
    g53c_places_report();
#endif
#ifdef COLI_CUDA
    g53u_places_report();
#endif
    g_g53_mux_turns = NULL;
    free(turns);
    return 1;
}

/* --- Dashboard: Brain e Profile ------------------------------------------
 * Il server legge quattro righe dallo stdout del motore e nient'altro:
 *   EMAP rows cols hex   griglia (layer sparsi x esperti), una volta all'avvio
 *   HITS rows cols hex   bitmap degli esperti toccati nel turno, a fine turno
 *   PROF + 9 numeri      tempi per fase del turno
 * colibri.c le emette da mesi (telemetry.h); deepseek_v4.c anche. Qui non
 * c'erano, e le due schede su GLM-5.3-Flash restavano vuote: non c'era
 * niente da attivare, mancava l'emissione. Stesso formato byte per byte,
 * cosi' la dashboard non distingue i motori.
 *
 * Fasi che questo motore misura: disco (expert_read, muro del batch),
 * matmul esperti (ffn_layer meno il disco), attention (mla/kda), testa
 * (mv su lm_head). L'attesa asincrona non esiste qui: glm53 legge in modo
 * sincrono, quindi expert_wait_s e' 0 per costruzione, non per omissione. */
static pthread_mutex_t g_ehit_mx = PTHREAD_MUTEX_INITIALIZER;
static void ehit_mark(GModel *m, int layer, int eid) {
    const Cfg *c = &m->c;
    /* The first touch can come from a parallel region (qwen36: the tier
     * warmstart's omp loop calls expert_get from twelve threads at once):
     * one thread published m->ehit while it was still filling the rows and
     * a sibling dereferenced m->ehit[layer] == NULL -- SIGSEGV in about one
     * run in twelve on a CUDA warmstart. Build the table privately, publish
     * it once under a lock (double-checked), and read it with acquire order. */
    uint8_t **ehit = __atomic_load_n(&m->ehit, __ATOMIC_ACQUIRE);
    if (!ehit) {
        pthread_mutex_lock(&g_ehit_mx);
        ehit = m->ehit;
        if (!ehit) {
            ehit = calloc((size_t)c->n_layers, sizeof(uint8_t *));
            for (int i = 0; i < c->n_layers; i++) ehit[i] = calloc((size_t)c->n_experts, 1);
            __atomic_store_n(&m->ehit, ehit, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&g_ehit_mx);
    }
    if (layer >= 0 && layer < c->n_layers && eid >= 0 && eid < c->n_experts) ehit[layer][eid] = 1;
}
static int dash_rows(const GModel *m) {
    int rows = 0;
    for (int i = m->c.first_dense; i < m->c.n_layers; i++) if (i >= m->layer_begin && i < m->layer_end) rows++;
    return rows;
}
static void emap_emit(GModel *m) {
    const Cfg *c = &m->c;
    const int rows = dash_rows(m), cols = c->n_experts;
    char *hex = malloc((size_t)rows * cols * 2 + 1); int w = 0;
    for (int i = c->first_dense; i < c->n_layers; i++) {
        if (i < m->layer_begin || i >= m->layer_end) continue;
        for (int e = 0; e < cols; e++) {
            int tier = 0;                       /* 0 = su disco, 1 = in RAM (cache), 2 = sul device */
            if (m->ecache) { const LCache *cache = &m->ecache[i];
                for (int j = 0; j < cache->n; j++) if (cache->s[j].eid == e) { tier = 1; break; } }
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
            int held = XT(map_tier)(i, e);   /* 2 on the device, 1 in its host pool (RAM) */
            if (held) tier = held;
#endif
            const int b = tier << 6;            /* nessun contatore di calore qui: heat = 0 */
            hex[w++] = "0123456789abcdef"[b >> 4]; hex[w++] = "0123456789abcdef"[b & 15];
        }
    }
    hex[w] = 0;
    serve_line("EMAP %d %d %s\n", rows, cols, hex); free(hex);
}
static void hits_emit(GModel *m) {
    const Cfg *c = &m->c;
    /* Un turno che non ha toccato esperti (tutto denso, o tutto riuso) emette
     * una bitmap a zero: la dashboard deve vedere QUESTO turno, non l'ultimo
     * che ha avuto hit. */
    if (!m->ehit) ehit_mark(m, -1, -1);
    const int rows = dash_rows(m), cols = c->n_experts, nb = (rows * cols + 7) / 8;
    uint8_t *bm = calloc((size_t)nb, 1); int bit = 0;
    for (int i = c->first_dense; i < c->n_layers; i++) {
        if (i < m->layer_begin || i >= m->layer_end) continue;
        for (int e = 0; e < cols; e++, bit++)
            if (m->ehit[i][e]) { bm[bit >> 3] |= (uint8_t)(1 << (bit & 7)); m->ehit[i][e] = 0; }
    }
    char *hex = malloc((size_t)nb * 2 + 1); int w = 0;
    for (int b = 0; b < nb; b++) { hex[w++] = "0123456789abcdef"[bm[b] >> 4]; hex[w++] = "0123456789abcdef"[bm[b] & 15]; }
    hex[w] = 0;
    serve_line("HITS %d %d %s\n", rows, cols, hex); free(hex); free(bm);
}

#if defined(COLI_VULKAN) || defined(COLI_CUDA)
/* ---- the routed experts' tier, at startup (COLI_VULKAN=1, or COLI_CUDA=1: cu_tier.h) --------
 * After the weights and the history (glm53_telemetry_init): the streaming container's
 * int4-gs64 experts are described to the shared tier (vk_tier.c) and its warm start
 * reads the history's hottest. A device without the tier gets the resident matrices
 * back (the dense default for a run with no expert tier). */
/* the device the tier runs on: whether it is open, a block type's elements there (0: no device
 * form), and what its dense part still takes (the CUDA tier's engine keeps it on the CPU) */
static int g53_tier_dev(void) {
#ifdef COLI_CUDA
    if (xt_cuda()) return g_g53_cu;
#endif
#ifdef COLI_VULKAN
    return g_vk_ready;
#else
    return 0;
#endif
}
static int g53_block_elems(int fmt) {
#ifdef COLI_CUDA
    if (xt_cuda()) return coli_cuda_block_elems(fmt);
#endif
#ifdef COLI_VULKAN
    return coli_vk_block_elems(fmt);
#else
    (void)fmt; return 0;
#endif
}
static int glm53_in_ram(void *ctx, int layer, int eid) {
    const GModel *m = ctx;
    if (!m->ecache || layer < 0 || layer >= m->c.n_layers) return 0;
    const LCache *cache = &m->ecache[layer];
    for (int j = 0; j < cache->n; j++) if (cache->s[j].eid == eid) return 1;
    return 0;
}
/* The tier's host pool took `bytes` of the RAM the expert cache was sized from (vk_tier.h,
 * ram_given): fewer slots a layer, top-k at least (COLI_VK_TIER_HOST_GB sizes the pool
 * instead, and the cache keeps its size). */
static void glm53_ram_given(void *ctx, size_t bytes) {
    GModel *m = ctx;
    const Cfg *c = &m->c;
    const int from = c->first_dense > m->layer_begin ? c->first_dense : m->layer_begin, sparse = m->layer_end - from;
    if (!m->ecache || sparse < 1 || !m->e_slot) return;
    const size_t per = (size_t)m->e_slot * (size_t)sparse;   /* a slot in every sparse layer */
    const int cut = (int)((bytes + per - 1) / per);
    int was = 0, now = 0;
    for (int i = from; i < m->layer_end; i++) {
        LCache *cache = &m->ecache[i];
        int cap = cache->cap - cut;
        if (cap < c->topk) cap = c->topk;
        if (cap < cache->n) cap = cache->n;   /* slots filled already stay */
        if (cap > cache->cap) cap = cache->cap;
        was = cache->cap; now = cap; cache->cap = cap;
    }
    fprintf(stderr, "%s glm53: the tier's host pool took %.1f GiB of the RAM the expert cache was sized from: %d slots a layer, not %d\n",
            XT_TAG, bytes / 1073741824.0, now, was);
}
#ifdef COLI_VULKAN
/* Bytes the resident matrices will take on the device: they upload at first use,
 * after the tier has taken its budget. */
static size_t glm53_mat_dev_bytes(const Mat *w) {
    if (!w->resident || (w->fmt != 0 && w->fmt != 1 && w->fmt != 4) || w->rows < 1 || w->columns < 1) return 0;
    const size_t r = (size_t)w->rows, cl = (size_t)w->columns;
    if (w->fmt == 0) return coli_vk_f32_payload(w->f, w->columns, w->rows);   /* bf16 or f16 where exact */
    return w->fmt == 1 ? r * cl + r * 4 : r * ((cl + 1) / 2) + r * ((cl + w->gs - 1) / w->gs) * 4;
}
static size_t glm53_dense_dev_bytes(const GModel *m) {
    size_t b = glm53_mat_dev_bytes(&m->head);
    for (int i = m->layer_begin; i < m->layer_end; i++) {
        const GLayer *l = &m->layer[i];
        const Mat *all[] = {&l->kq, &l->kk, &l->kv, &l->ko, &l->kga, &l->kgb, &l->kfa, &l->kfb, &l->kb,
                            &l->qa, &l->qb, &l->kva, &l->kvb_kt, &l->kvb_v, &l->o, &l->iwq, &l->iwk,
                            &l->iwp, &l->ikpg, &l->dg, &l->du, &l->dd, &l->rg, &l->ru, &l->rd};
        for (size_t k = 0; k < sizeof(all) / sizeof(all[0]); k++) b += glm53_mat_dev_bytes(all[k]);
    }
    return b;
}
#endif
#ifdef COLI_CUDA
/* the resident matrices as the CUDA device would hold them (cu_dense.h), the head and the layers' */
static size_t glm53_cu_dense_bytes(const GModel *m) {
    size_t b = 0;
    const Mat *head = &m->head;
    if (head->resident) b += cud_bytes(head->fmt == G53_GGML ? 100 + head->gs : head->fmt, head->rows, head->columns, head->gs);
    for (int i = m->layer_begin; i < m->layer_end; i++) {
        const GLayer *l = &m->layer[i];
        const Mat *all[] = {&l->kq, &l->kk, &l->kv, &l->ko, &l->kga, &l->kgb, &l->kfa, &l->kfb, &l->kb,
                            &l->qa, &l->qb, &l->kva, &l->kvb_kt, &l->kvb_v, &l->o, &l->iwq, &l->iwk,
                            &l->iwp, &l->ikpg, &l->dg, &l->du, &l->dd, &l->rg, &l->ru, &l->rd};
        for (size_t k = 0; k < sizeof(all) / sizeof(all[0]); k++)
            if (all[k]->resident)
                b += cud_bytes(all[k]->fmt == G53_GGML ? 100 + all[k]->gs : all[k]->fmt, all[k]->rows, all[k]->columns, all[k]->gs);
    }
    return b;
}
#endif
/* what the dense part still puts on the tier's device after it starts */
static size_t g53_tier_dense_bytes(const GModel *m) {
#ifdef COLI_CUDA
    if (xt_cuda()) return g_g53_cud;
#endif
#ifdef COLI_VULKAN
    if (!xt_cuda())   /* a partial chain: nothing more of the trunk goes up, but the chain's first
                       * forward allocates its scratch and the N layers' MLA caches */
        return g_g53_partial ? g_g53c_lazy : (g_vk_dense && !coli_vk_dense_device_only() ? glm53_dense_dev_bytes(m) : 0) +
               (coli_kv_plan() ? g_g53c_mir_sum : 0);   /* planned: a whole chain's MLA mirrors too (coli_kv_plan.h) */
#endif
    (void)m; return 0;
}
/* a serve slot's context as slots_init will read it (GLM53_MAXT, 8192) */
static int g53_slot_ctx_env(void) {
    const char *mt = getenv("GLM53_MAXT");
    int t = mt ? atoi(mt) : 8192;
    return t < 64 ? 64 : t;
}
/* KV_SLOTS > 1 with the multiplexed serve and COLI_KV_PLAN: the sessions' places past the chain's own, kept out of
 * the expert tier's budget when it is sized: as many as half the device's free memory holds then (qwen38's and
 * deepseek_v41's rule), a place at a slot's context. Read before slots_init, as it reads them. The chains admit a
 * planned place leaving 64 MiB free instead of 512 (glm53_chain.h, glm53_cuchain.h), and a Vulkan chain's prompt
 * chunks leave the room too (vkc_set_places_room). Without it the tier took the device's memory and one session
 * held the only place: GLM-5.3 Flash at 16384 positions, 4 conversations, about 900 hand-overs in 4 answers. */
static size_t g53_places_plan_bytes(const GModel *m) {
    const char *ks = getenv("KV_SLOTS"), *mx = getenv("GLM53_MUX");
    int n = ks ? atoi(ks) : 1;
    if (n > GLM53_MAX_SLOTS) n = GLM53_MAX_SLOTS;
    if (n < 2 || (mx && *mx == '0') || !coli_kv_plan()) return 0;
    size_t fr = 0;
#ifdef COLI_CUDA
    if (xt_cuda()) {
        if (!g53u_wanted(m)) return 0;
        size_t tot = 0; coli_cuda_mem_info(coli_cuda_device_at(0), &fr, &tot);
    }
#endif
#ifdef COLI_VULKAN
    if (!xt_cuda()) {
        if (!g_vk_ready || g_g53_partial) return 0;   /* a partial chain keeps no places */
        fr = vkc_dev_avail();
    }
#endif
    if (!fr) return 0;
    const Cfg *c = &m->c; const size_t rows = (size_t)g53_slot_ctx_env();
    /* the latent's element as the chain will take it (COLI_VK_KV16, COLI_CUDA_KV16: float16 where the device does) */
    size_t le = 4;
#ifdef COLI_CUDA
    if (xt_cuda()) le = g53u_lat16_want(c) ? 2 : 4;
#endif
#ifdef COLI_VULKAN
    if (!xt_cuda()) le = g53c_lat16_want(c) ? 2 : 4;
#endif
    size_t per = 0;
    for (int i = 0; i < c->n_layers; i++)
        per += c->is_full[i] ? rows * c->kv_lora * le + rows * 2 * (size_t)c->index_hd * 4 + (rows / c->index_kpool + 1) * c->index_hd * 4
                             : (size_t)3 * c->kda_proj * c->conv_k * 4 + (size_t)c->kda_heads * c->kda_hd * c->kda_hd * 4;
    const size_t margin = (size_t)512 << 20, avail = fr / 2;
    int p = 1;
    while (p < n && (size_t)p * per + margin <= avail) p++;
    g_g53_places_plan = p;
    fprintf(stderr, "[glm53] KV plan: %d of KV_SLOTS=%d sessions keep their state on the device, %.2f GiB each\n",
            p, n, per / 1073741824.0);
#ifdef COLI_VULKAN
    if (!xt_cuda()) vkc_set_places_room((size_t)(p - 1) * per);
#endif
    return (size_t)(p - 1) * per;
}
/* The state a serve allocates once it runs: every slot's session at GLM53_MAXT
 * (session_open's latent, index keys and gates; the KDA layers' state), which the
 * tier's host pool must leave in RAM. Read before slots_init, as it reads them. */
static size_t g53_state_later(const GModel *m) {
    const Cfg *c = &m->c;
    const char *ks = getenv("KV_SLOTS"), *mt = getenv("GLM53_MAXT");
    int slots = ks ? atoi(ks) : 1, t = mt ? atoi(mt) : 8192;
    if (slots < 1) slots = 1;
    if (slots > GLM53_MAX_SLOTS) slots = GLM53_MAX_SLOTS;
    if (t < 64) t = 64;
    size_t b = 0;
    for (int i = 0; i < c->n_layers; i++)
        if (c->is_full[i]) b += (size_t)t * (size_t)(c->kv_lora + 2 * c->index_hd) * sizeof(float);
        else if (c->kda_proj) b += (size_t)c->kda_heads * c->kda_hd * c->kda_hd * sizeof(float);
    return b * (size_t)slots;
}
static void glm53_vk_tier_start(GModel *m) {
    if (!g53_tier_dev()) return;
    const Cfg *c = &m->c;
    if (m->streaming && c->n_experts > 0 && XT(wanted)() && !(c->swiglu_limit > 0.f))
        fprintf(stderr, "%s tier glm53: swiglu_limit is %g; the CPU clamps there (swiglu_clamped) and "
                        "the device would not, so the routed experts stay on the CPU\n", XT_TAG, c->swiglu_limit);
    else if (m->streaming && c->n_experts > 0 && XT(wanted)()) {
        const int from = c->first_dense > m->layer_begin ? c->first_dense : m->layer_begin;
        const int sparse = m->layer_end > from ? m->layer_end - from : 0;
        const int cap = m->ecache && sparse ? m->ecache[from].cap : 0;
        VktFmt gu = {VKT_SRC_I4U_PAIRS_GS, 64}, dn = gu, *lgu = NULL, *ldn = NULL;
        const char *no = NULL;
        if (m->gx) {
            /* a GGUF's experts go to the device as the file has them (shaders/blockdec.glsl),
             * each layer its types as published files mix them; the layers without experts
             * take the first sparse layer's */
            const int L = c->n_layers;
            lgu = malloc((size_t)L * sizeof *lgu); ldn = malloc((size_t)L * sizeof *ldn);
            if (!lgu || !ldn) no = "out of memory";
            for (int l = from; !no && l < m->layer_end; l++) {
                const int *t3 = m->gx_t + 3 * l;
                const int bg = g53_block_elems(100 + t3[0]), bd = g53_block_elems(100 + t3[2]);
                if (t3[0] != t3[1]) no = "gate and up differ in type";
                else if (!bg || !bd || c->hidden % bg || c->moe_inter % bd) no = "a type without a device form";
                lgu[l] = (VktFmt){(VktSrc)(VKT_SRC_GGML + t3[0]), 0};
                ldn[l] = (VktFmt){(VktSrc)(VKT_SRC_GGML + t3[2]), 0};
            }
            int best = from, bestn = 0, forms = 0;
            for (int l = from; !no && l < m->layer_end; l++) {
                int n = 0, seen = 0;
                for (int j = from; j < m->layer_end; j++)
                    if (lgu[j].kind == lgu[l].kind && ldn[j].kind == ldn[l].kind) { n++; if (j < l) seen = 1; }
                forms += !seen;
                if (n > bestn) { bestn = n; best = l; }
            }
            if (!no && forms > VKT_FORMS - 1) no = "more distinct types than the tier holds";
            if (!no) {
                for (int l = 0; l < L; l++) if (l < from || l >= m->layer_end) { lgu[l] = lgu[best]; ldn[l] = ldn[best]; }
                gu = lgu[best]; dn = ldn[best];
                fprintf(stderr, "%s tier glm53: the GGUF experts' blocks go to the device as the file has them (%s gate/up, %s down",
                        XT_TAG, gq_type_name(m->gx_t[3 * best]), gq_type_name(m->gx_t[3 * best + 2]));
                if (forms > 1) fprintf(stderr, " on %d of %d layers, the others their own types", bestn, sparse);
                fprintf(stderr, ")\n");
                if (forms == 1) { free(lgu); free(ldn); lgu = ldn = NULL; }
            } else {
                free(lgu); free(ldn); lgu = ldn = NULL;
                fprintf(stderr, "%s tier glm53: the GGUF's experts: %s; the routed experts stay on the CPU\n", XT_TAG, no);
            }
        }
        VktConfig vc = {.engine = "glm53", .layers = c->n_layers, .experts = c->n_experts,
                        .hidden = c->hidden, .inter = c->moe_inter, .topk = c->topk,
                        .gate_up = gu, .down = dn, .layer_gate_up = lgu, .layer_down = ldn,
                        .act = VKT_ACT_SWIGLU, .act_limit = c->swiglu_limit,
                        .max_rows = GLM53_VK_ROWS * c->topk,
                        .ram_reserve = (size_t)cap * (size_t)sparse * (size_t)m->e_slot,
                        .ram_floor = (size_t)c->topk * (size_t)sparse * (size_t)m->e_slot, .ram_given = glm53_ram_given,
                        .ram_later = g53_state_later(m) + glm53_ps_plan(),
                        /* a partial chain: nothing more of the trunk goes up, but the chain's first
                         * forward allocates its scratch and the N layers' MLA caches */
                        .dense_bytes = g53_tier_dense_bytes(m),
#ifdef COLI_CUDA
                        /* the CUDA chain's own room past the dense matrices (glm53_cuchain.h) */
                        .chain_bytes = xt_cuda() && g53u_wanted(m) ? g53u_plan_bytes(m, getenv("GLM53_MAXT") ? atoi(getenv("GLM53_MAXT")) : 8192) : 0,
#endif
                        .in_ram = glm53_in_ram, .ram_ctx = m,
                        .load = glm53_vk_load, .release = glm53_vk_unhold, .load_ctx = m,
                        .load_batch = glm53_vk_load_batch,
                        .cpu_plan = g53i_plan, .cpu_idle = g53i_idle};
        vc.chain_bytes += g53_places_plan_bytes(m);   /* KV_SLOTS > 1: the sessions' places past the chain's own */
#ifdef COLI_VULKAN
        if (!xt_cuda()) atexit(coli_vk_shutdown);   /* before the tier's start, which makes the expert batch's pipelines and can still refuse (no room): the device goes at exit either way, after the tier's teardown */
#endif
        const int tier_on = !no && XT(init)(&vc, rt_counts_all());
        free(lgu); free(ldn);   /* read during XT(init) only */
        if (tier_on) {
            atexit(XT(shutdown));
            const int all = c->n_layers * c->n_experts;
            int *pl = malloc((size_t)all * sizeof(int)), *pe = malloc((size_t)all * sizeof(int));
            const char *warm = getenv("COLI_VK_TIER_WARM");   /* 0: no warm start, the tier fills as experts pass by */
            const int n = pl && pe && !(warm && *warm == '0') ? XT(plan)(pl, pe, all) : 0;
            if (n > 0) {
                /* the warm start reads are not routing misses: the counters stay the run's */
                const long hits = m->hits, miss = m->miss; const uint64_t eb = m->ebytes;
                const double t0 = now_s();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
                for (int i = 0; i < n; i++) {
                    Slot tmp; memset(&tmp, 0, sizeof tmp); tmp.eid = -1;
                    expert_read(m, pl[i], pe[i], &tmp);
                    VktExpertSrc src = glm53_slot_src(m, pl[i], &tmp);
                    XT(put)(pl[i], pe[i], &src);
                    g53_slot_free(&tmp); free(tmp.vk_rows);
                }
                XT(put_done)();
                m->hits = hits; m->miss = miss; m->ebytes = eb;
                XT(warm_report)("glm53", n, now_s() - t0);
            }
            free(pl); free(pe);
        }
    }
#ifdef COLI_VULKAN
    if (!xt_cuda() && !XT(ready)() && !g_vk_dense) {   /* no tier after all: the default place */
        g_vk_dense = coli_vk_dense_decide("glm53", 0, 1);
        if (g_vk_dense) fprintf(stderr, "Vulkan: active for resident matrices\n");
    }
#endif
}
/* The device's lines at the end of a run or a serve turn. */
static void glm53_vk_report(const GModel *m, const char *scope) {
    if (!g53_tier_dev()) return;
    XT(report)(scope, (unsigned long long)m->hits, (unsigned long long)m->miss);
#ifdef COLI_VULKAN
    if (!xt_cuda()) fprintf(stderr, "[VK] glm53: %llu matmuls on the GPU\n", coli_vk_matmul_calls());
#endif
#ifdef COLI_CUDA
    if (xt_cuda()) cud_report("glm53");
#endif
}
#ifdef COLI_CUDA
/* COLI_CUDA=1 with no Vulkan tier: the CUDA device opens for the routed experts, the same tier
 * (cu_tier.h) holds them, and the resident dense matrices go to it as far as their budget goes
 * (cu_dense.h) */
/* The backend's devices: GPU_DEV (default 0), and with COLI_VK_DEV2 (its index; auto the first other, as the tier picks
 * it) that card too, so that the chain runs the tier's residents there (glm53_cuchain.h: more than one card); the first
 * alone when that card is not there. */
static int glm53_cuda_open(void) {
    const char *e = getenv("COLI_VK_DEV2"), *g = getenv("GPU_DEV");
    const int n = coli_cuda_available_device_count(), dev = g && *g ? atoi(g) : 0;
    int d[2] = {dev, -1};
    if (e && *e) d[1] = !strcmp(e, "auto") ? (dev == 0 ? 1 : 0) : atoi(e);
    if (d[1] >= 0 && d[1] < n && d[1] != dev && coli_cuda_init(d, 2)) return 1;
    return coli_cuda_init(d, 1);
}
static void glm53_cu_tier_start(GModel *m) {
    const char *cu = getenv("COLI_CUDA");
    if (!(cu && atoi(cu)) || XT(ready)() || !m->streaming || m->c.n_experts < 1 || !cut_wanted()) return;
    if (!glm53_cuda_open()) { fprintf(stderr, "[CUDA] glm53: no CUDA device, the routed experts stay on the CPU\n"); return; }
    g_g53_cu = 1;
    xt_use_cuda(1);
    /* the CUDA chain (glm53_cuchain.h) runs every layer on the card and wants every dense matrix
     * there: all of it with the chain's own bytes where they fit, as colibri.c and kimi_k3.c open
     * theirs; else cu_dense.h's half of the free memory, and the tier leaves either room. A V100 of
     * 16 GB kept GLM-5.3-Flash UD-Q4_K_XL's 8.11 GiB on the CPU under the half alone, and the chain,
     * which runs only with every matrix on the card, stayed off: the CPU ran the layers (#2608). */
    const int dev0 = coli_cuda_device_at(0);
    const size_t dense = glm53_cu_dense_bytes(m);
    g_g53_cud = 0;
    if (g53u_possible(m))
        g_g53_cud = cud_open_whole("glm53", dev0, dense, g53u_plan_bytes(m, getenv("GLM53_MAXT") ? atoi(getenv("GLM53_MAXT")) : 8192));
    if (!g_cud.on) g_g53_cud = cud_open("glm53", dev0, dense);
    glm53_vk_tier_start(m);
    if (!cut_ready()) { xt_use_cuda(0); g_g53_cu = 0; g_cud.on = 0; }
}
#endif
#endif

static void serve_loop(GModel *m, Tok *tokenizer) {
    coli_serve_binary_mode();
    setvbuf(stdin, NULL, _IONBF, 0);
    slots_init(m);
    serve_line("\x01\x01READY\x01\x01\n");
    /* Fra READY e STAT: il gateway lo legge nella stretta di mano, quindi sa
     * che modalita' serve prima della prima richiesta (docs/serve_protocol.md). */
    /* KV_SLOTS > 1: every conversation at once (serve_mux), concurrent=KV_SLOTS; GLM53_MUX=0 one request at a time
     * over them (serve_cancel_read answers SLOT_BUSY to a second), concurrent=1: the gateway keeps the others queued */
    {
        const char *mx = getenv("GLM53_MUX");
        g_g53_mux = g_n_slots > 1 && !(mx && *mx == '0');
    }
    serve_line("CAPS vision=%d concurrent=%d\n", m->has_vision ? 1 : 0, g_g53_mux ? g_n_slots : 1);
    serve_line("STAT 0 0.00 0.0 %.1f\n", rss_gb());
    /* La griglia va DOPO READY: il lettore di boot del server scarta tutto
     * fino al sentinel, e colibri.c fa lo stesso (READY, STAT, poi EMAP). */
    emap_emit(m);
    if (g_g53_mux) { serve_mux(m, tokenizer); coli_ps_report(&g_glm_ps); return; }
    for (;;) {
        ServeReq q; char verb[16];
#ifdef COLI_VULKAN
vkc_restart_if_lost("glm53");   /* a device lost for real: a fresh engine (the gateway) */
#endif
        if (!serve_read_req(stdin, &q, verb, sizeof(verb))) break;   /* EOF: si esce */
        if (!strcmp(verb, "SUBMIT")) {
            /* < 0: stdin e' finito mentre il turno girava. Il turno e' stato
             * servito per intero (e' la regola: "in-flight requests finish
             * first"), ma ora non c'e' piu' nessuno dall'altra parte, quindi si
             * esce senza riprovare a leggere. */
            int gateway_gone = serve_one(m, tokenizer, &q) < 0;
            free(q.payload);
            if (gateway_gone) break;
            /* La griglia va rimandata DOPO ogni turno, non solo dopo READY: al
             * boot la cache degli esperti e vuota, e quella fotografia a freddo
             * restava l'unica che il cruscotto avesse mai visto -- tutto grigio,
             * RAM 0, tutto su disco, per sempre. Le HITS erano gia' per turno,
             * ed e' per questo che il lampeggio funzionava e il colore no.
             * inkling.c, kimi_k3.c, qwen38.c, deepseek_v41.c e colibri.c fanno
             * gia' cosi'. */
            emap_emit(m);
        } else if (!strcmp(verb, "IMAGE")) {
            /* annunciata: nessuna risposta, la si usa al SUBMIT che segue */
        } else if (!strcmp(verb, "BAD_FRAME")) {
            serve_line("ERROR %llu BAD_FRAME\n", q.id);
        } else if (!strcmp(verb, "CANCEL")) {
            /* Un CANCEL per una richiesta in volo non arriva piu' qui: il ciclo
             * di decode lo vede da solo, una volta per token
             * (serve_cancel_pending, #1332). Questo ramo resta per l'id che non
             * conosciamo -- una richiesta gia' chiusa, o mai vista -- ed e' il
             * NOT_FOUND che il protocollo documenta. */
            serve_line("ERROR %llu NOT_FOUND\n", q.id);
        }
        /* STOP e le righe che non riconosciamo si ignorano: la regola di
         * compatibilita' del protocollo vale in tutte e due le direzioni. Uno
         * STOP per la richiesta in volo non passa di qui -- lo raccoglie il
         * ciclo di decode, che chiude il turno col DONE normale -- e uno STOP
         * per un id gia' chiuso non ha niente da fermare ne' nessuno che
         * aspetti una risposta: il gateway manda STOP e poi continua a leggere
         * fino al DONE, non si mette in attesa di un ack. */
    }
    coli_ps_report(&g_glm_ps);
}

#ifndef GLM53_NO_MAIN
int main(int argc, char **argv) {
    coli_env_sycl_aliases();   /* a SYCL build: COLI_SYCL<x> is read as COLI_CUDA<x>; first, before the OpenMP re-exec */
#if defined(COLI_CUDA) && defined(COLI_VULKAN)
    {   /* A build with both backends runs on Vulkan, the same card, when CUDA was asked for
         * (COLI_CUDA=1) and COLI_VULKAN was not set: the dense chain runs a layer's work on the card in one
         * frame, where the CUDA path (cu_dense.h) takes a matrix at a time. COLI_VULKAN=0 keeps the CUDA
         * tier; without a Vulkan device the CUDA tier still starts. */
        const char *cu = getenv("COLI_CUDA"), *vk = getenv("COLI_VULKAN");
        if (cu && atoi(cu) && !(vk && *vk)) {
            setenv("COLI_VULKAN", "1", 1);
            fprintf(stderr, "[CUDA] glm53: a build with Vulkan runs on it, the same card, its dense chain and expert tier "
                            "(COLI_VULKAN=0 keeps the CUDA tier)\n");
        }
    }
#endif
    coli_env_check(CE_GLM53, "glm53");
    coli_env_dump(CE_GLM53, "glm53");
    /* Physical-core team sizing, the same shared helper colibri/inkling/
     * kimi_k3/olmoe/deepseek-v41 call. This engine has no OpenMP sizing of its
     * own, so on an SMT host it ran one thread per logical CPU; #718 measured
     * +2.3x from this alone on a 16C/32T part and the effect grows with the
     * logical/core ratio. OMP_NUM_THREADS wins, COLI_NO_OMP_TUNE=1 disables. */
    coli_omp_tune_threads("glm53");
    const char *dir = NULL, *ids = NULL, *patch_file = NULL, *prompt_text = NULL;
    int greedy = 0, show_logits = 0, grid_h = 0, grid_w = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids = argv[++i];
        else if (!strcmp(argv[i], "--greedy") && i + 1 < argc) greedy = coli_arg_int(argv[++i], "--greedy");
        else if (!strcmp(argv[i], "--logits")) show_logits = 1;
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt_text = argv[++i];
        else if (!strcmp(argv[i], "--patches") && i + 1 < argc) patch_file = argv[++i];
        else if (!strcmp(argv[i], "--grid") && i + 1 < argc &&
                 sscanf(argv[++i], "%dx%d", &grid_h, &grid_w) == 2) continue;
        else if (argv[i][0] >= '0' && argv[i][0] <= '9') {
            /* Capienza posizionale: e' cosi' che il gateway lancia ogni motore
             * (openai_server.py, Engine.__init__). Zero vuol dire "decidila
             * tu", che qui e' il budget misurato dalla RAM disponibile. */
            const int cap = coli_arg_int(argv[i], "cache/layer");
            if (cap > 0) g_cap_override = cap;
        }
        else { fprintf(stderr, "unknown argument: %s\n", argv[i]); return 2; }
    }
    /* EXPERT_WORKER=1: no generation here, only this model's routed experts
     * served to a coordinator's CLUSTER_WORKERS (see glm53_expert_worker). */
    if (getenv("EXPERT_WORKER") && atoi(getenv("EXPERT_WORKER"))) {
        const char *snap = dir ? dir : getenv("SNAP");
        if (!snap) { fprintf(stderr, "EXPERT_WORKER requires --model or SNAP\n"); return 2; }
        const char *port_env = getenv("CLUSTER_WORKER_PORT");
        const int port = port_env ? atoi(port_env) : 9100;
        if (port < 1 || port > 65535) { fprintf(stderr, "CLUSTER_WORKER_PORT must be 1..65535\n"); return 2; }
        return glm53_expert_worker(snap, port);
    }
    /* SERVE=1 e SNAP=<dir>: il motore non e' piu' una CLI ma il capo di una
     * pipa, e il modello arriva dall'ambiente perche' e' cosi' che lo lancia
     * openai_server.py. */
    if (getenv("SERVE")) {
        const char *snap = getenv("SNAP");
        if (!snap) { fprintf(stderr, "SERVE requires SNAP to select a model\n"); return 2; }
        GModel served;
        memset(&served, 0, sizeof(served));
        model_load(&served, snap);
        glm53_telemetry_init(snap, &served.c);
#ifdef COLI_VULKAN
        glm53_vk_tier_start(&served);   /* after the history: the warm start reads it */
        g53c_atexit();                  /* after the tier's: the chain goes before the device */
#endif
#ifdef COLI_CUDA
        glm53_cu_tier_start(&served);   /* COLI_CUDA=1 with no Vulkan tier: the tier on the CUDA device */
#endif
#ifdef COLI_VULKAN
#endif
        Tok serve_tok;
        char tokenizer_path[1024];
        snprintf(tokenizer_path, sizeof(tokenizer_path), "%s/tokenizer.json", snap);
        tok_load(&serve_tok, tokenizer_path);
        const char *batch = getenv("SERVE_BATCH");
        arm_stops(snap, &serve_tok, batch && atoi(batch));
        coli_rt_term_arm();   /* SIGTERM must reach the save below (#1629) */
        serve_loop(&served, &serve_tok);
        glm53_telemetry_save();
        rt_destroy();
        tok_free(&serve_tok);
        return 0;
    }

    if (!dir || (!ids && !prompt_text)) {
        fprintf(stderr, "usage: %s --model DIR (--prompt TEXT | --ids a,b,c)\n"
                        "         [--greedy N] [--logits] [--patches FILE.f32 --grid HxW]\n",
                argv[0]);
        return 2;
    }
    if (ids && prompt_text) {
        fprintf(stderr, "--prompt and --ids are mutually exclusive\n");
        return 2;
    }
    if (!!patch_file != (grid_h > 0 && grid_w > 0)) {
        fprintf(stderr, "--patches and --grid must be used together\n");
        return 2;
    }
    int capacity = 1024, count = 0;
    int *tokens = malloc((size_t)capacity * sizeof(int));
    Tok tokenizer; int has_tokenizer = 0;

    if (prompt_text) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/tokenizer.json", dir);
        tok_load(&tokenizer, path);
        has_tokenizer = 1;
        const int room = 1 << 16;
        tokens = realloc(tokens, (size_t)room * sizeof(int));
        capacity = room;
        count = tok_encode(&tokenizer, prompt_text, (int)strlen(prompt_text), tokens, room);
    } else {
        for (const char *p = ids; *p; ) {
            char *end;
            long value = strtol(p, &end, 10);
            if (end == p) break;
            if (count == capacity) tokens = realloc(tokens, (size_t)(capacity *= 2) * sizeof(int));
            tokens[count++] = (int)value;
            p = (*end == ',') ? end + 1 : end;
        }
    }
    if (!count) { fprintf(stderr, "no tokens in prompt\n"); return 2; }

    GModel model;
    memset(&model, 0, sizeof(model));     /* contatori e puntatori opzionali */
    const double load_start = now_s();
    model_load(&model, dir);
    glm53_telemetry_init(dir, &model.c);
#ifdef COLI_VULKAN
    glm53_vk_tier_start(&model);   /* after the history: the warm start reads it */
    g53c_atexit();                 /* after the tier's: the chain goes before the device */
#endif
#ifdef COLI_CUDA
    glm53_cu_tier_start(&model);   /* COLI_CUDA=1 with no Vulkan tier: the tier on the CUDA device */
#endif
#ifdef COLI_VULKAN
#endif
    const double load_seconds = now_s() - load_start;
    if (getenv("GLM53_VERBOSE")) cfg_report(&model.c);

    float *vision = NULL;
    int n_vision = 0;
    if (patch_file) {
        const ColiVisionConfig *vc = &model.vision.config;
        if (!model.has_vision) {
            fprintf(stderr, "--patches requested but this checkpoint does not include the vision tower\n");
            return 2;
        }
        const size_t per_patch = (size_t)vc->in_channels * vc->temporal * vc->patch * vc->patch;
        const size_t wanted = (size_t)grid_h * grid_w * per_patch;
        FILE *f = fopen(patch_file, "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", patch_file); return 2; }
        float *patches = malloc(wanted * sizeof(float));
        if (!patches) { fprintf(stderr, "OOM allocating patches\n"); return 2; }
        size_t got = fread(patches, sizeof(float), wanted, f);
        /* Una patch corta darebbe comunque un'uscita, con la coda letta da
         * memoria non inizializzata: meglio fermarsi e dire di quanto. */
        if (got != wanted) {
            fprintf(stderr, "%s: got %zu floats, expected %zu for a %dx%d grid\n",
                    patch_file, got, wanted, grid_h, grid_w);
            return 2;
        }
        fclose(f);
        vision = vision_encode(&model, patches, grid_h, grid_w, &n_vision);
        free(patches);
        printf("vision_tokens %d\n", n_vision);
    }

    /* Una sola sessione per tutta la generazione: il prompt si prefilla una
     * volta e ogni token dopo costa un token, non tutto il prefisso. */
    GSession *session = session_open(&model, count + (greedy > 0 ? greedy : 0) + 1);
    const double prefill_start = now_s();
    float *logits = forward_prefill(&model, session, tokens, count, vision, n_vision, 1,
                                    NULL, NULL);
    if (getenv("GLM53_VERBOSE")) {
        fprintf(stderr, "load %.1fs, prefill %d tokens in %.1fs\n",
                load_seconds, count, now_s() - prefill_start);
        fprintf(stderr, "prefill profile: attention %.1fs, ffn %.1fs (disk %.1fs), "
                        "head %.1fs\n", model.t_attn, model.t_ffn, model.t_disk, model.t_head);
    }
    printf("teacher_forcing");
    for (int t = 0; t < count; t++)
        printf(" %d", argmax(logits + (size_t)t * model.c.vocab, model.c.vocab));
    printf("\n");
    if (show_logits) {
        printf("last_logits");
        const float *last = logits + (size_t)(count - 1) * model.c.vocab;
        for (int v = 0; v < model.c.vocab; v++) printf(" %.9g", last[v]);
        printf("\n");
    }
    if (greedy > 0) {
        int stops[8];
        const int n_stops = has_tokenizer ? load_stops(dir, stops, 8) : 0;
        /* Il costo per token misurato qui e non ricavato per sottrazione dal
         * tempo totale: caricamento e prefill costano quanto costano, e
         * confonderli col decode ha gia' fatto sbagliare un confronto. */
        const double decode_start = now_s();
        int produced = 0;
        /* `rows` dice quante righe ha l'ultimo blocco di logit: il prefill ne
         * restituisce una per posizione, un passo incrementale una sola. In
         * entrambi i casi quella che serve e' l'ultima. */
        int rows = count;
        if (!has_tokenizer) printf("greedy");
        for (int step = 0; step < greedy; step++) {
            int next = argmax(logits + (size_t)(rows - 1) * model.c.vocab, model.c.vocab);
            free(logits);
            logits = NULL;
            int done = 0;
            for (int i = 0; i < n_stops; i++) if (next == stops[i]) done = 1;
            if (done) break;
            if (has_tokenizer) {
                char piece[512];
                int written = tok_decode(&tokenizer, &next, 1, piece, sizeof(piece) - 1);
                fwrite(piece, 1, (size_t)written, stdout);
                fflush(stdout);
            } else {
                printf(" %d", next);
            }
            /* Il token nuovo non e' mai un segnaposto immagine: la torre ha
             * gia' dato i suoi embedding durante il prefill. */
            logits = forward_span(&model, session, &next, 1, NULL, 0);
            rows = 1;
            produced++;
        }
        printf("\n");
        const double spent = now_s() - decode_start;
        if (produced)
            printf("decode %d token in %.1fs = %.3f tok/s (%.1f s/token)\n",
                   produced, spent, produced / spent, spent / produced);
    }
    if (has_tokenizer) tok_free(&tokenizer);
    /* Contatori della cache esperti: servono a un test per accorgersi se lo
     * streaming e' stato aggirato invece che esercitato. */
    if (model.streaming)
        printf("experts hits %ld miss %ld bytes %llu\n",
               model.hits, model.miss, (unsigned long long)model.ebytes);
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
    glm53_vk_report(&model, "run");
#endif
#ifdef COLI_CUDA
    g53u_report();
#endif
#ifdef COLI_VULKAN
    g53c_report();
#endif
#ifdef COLI_METAL
    if (g_metal_ready && getenv("GLM53_VERBOSE") && atoi(getenv("GLM53_VERBOSE")))
        printf("metal moe attempts %llu ok %llu fallback %llu rows %llu\n",
               (unsigned long long)g_metal_moe_attempt,
               (unsigned long long)g_metal_moe_ok,
               (unsigned long long)g_metal_moe_fallback,
               (unsigned long long)g_metal_moe_rows);
#endif
    free(logits);
    session_close(&model, session);
    glm53_telemetry_save();
    rt_destroy();
    free(vision);
    free(tokens);
    return 0;
}
#endif /* GLM53_NO_MAIN */

/* ================= segment adapter =================
 *
 * Un segment esegue un INTERVALLO di layer su attivazioni, non un modello
 * intero su token: entrano H flussi residui per posizione, escono gli stessi
 * flussi dopo quei layer. Embedding e testa stanno agli estremi della catena e
 * non in mezzo, quindi qui non si caricano proprio.
 *
 * Lo stato della conversazione appartiene alla sessione, i pesi al motore. Un
 * ospite puo' tenere piu' motori nello stesso processo, quindi qui non ci sono
 * variabili globali e ogni allocazione ha il suo rilascio.
 */
#ifdef COLI_SEGMENT_ADAPTER
#include <pthread.h>
#include "segment_runtime.h"
#include "segment_adapters.h"
#include "segment_adapter_internal.h"

typedef struct {
    GModel model;
    uint32_t layer_begin, layer_end, context_tokens, state_width;
    pthread_mutex_t run_lock;
} Glm53SegmentEngine;

typedef struct {
    Glm53SegmentEngine *engine;
    GSession *session;
    uint32_t context_tokens, position;
} Glm53SegmentSession;

/* I pezzi di stato che uno snapshot deve portarsi dietro, nell'ordine in cui
 * si scrivono. Un layer DSA tiene il latente MLA e le due file dell'indexer,
 * un layer KDA la ricorrenza e la finestra della convoluzione. */
static size_t glm53_segment_spans(const Glm53SegmentEngine *engine,
                                  const Glm53SegmentSession *session,
                                  ColiSegmentStateSpan *spans, size_t capacity) {
    const Cfg *c = &engine->model.c;
    const size_t cap = session->context_tokens;
    size_t count = 0;
    for (uint32_t i = engine->layer_begin; i < engine->layer_end; i++) {
        GLayerState *st = &session->session->layer[i];
        if (c->is_full[i]) {
            if (count + 3 > capacity) return 0;
            spans[count++] = (ColiSegmentStateSpan){ st->latent, cap * (size_t)c->kv_lora * sizeof(float) };
            spans[count++] = (ColiSegmentStateSpan){ st->ikeys, cap * (size_t)c->index_hd * sizeof(float) };
            spans[count++] = (ColiSegmentStateSpan){ st->igates, cap * (size_t)c->index_hd * sizeof(float) };
        } else if (c->kda_proj) {
            if (count + 2 > capacity) return 0;
            spans[count++] = (ColiSegmentStateSpan){
                st->kda_state, (size_t)c->kda_heads * c->kda_hd * c->kda_hd * sizeof(float) };
            spans[count++] = (ColiSegmentStateSpan){
                st->kda_window, 3u * (size_t)c->kda_proj * c->conv_k * sizeof(float) };
        }
    }
    return count;
}

#define GLM53_SEGMENT_MAX_SPANS 512

static int glm53_segment_engine_open(void **engine_impl,
                                     ColiSegmentCapabilities *capabilities,
                                     const ColiSegmentEngineOptions *options,
                                     char *error, size_t error_size) {
    if (!engine_impl || !capabilities || !options || !options->model_dir)
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 Segment needs a model directory");
    Glm53SegmentEngine *engine = calloc(1, sizeof(*engine));
    if (!engine)
        return coli_segment_adapter_error(error, error_size,
                                          "out of memory opening GLM-5.3 Segment");

    /* Solo i layer chiesti: e' quello che promette RANGE_NATIVE, e caricare il
     * resto vorrebbe dire tenere in RAM i pesi che macina un'altra macchina. */
    const int begin = (int)options->layer_begin;
    const int end = options->layer_end ? (int)options->layer_end : -1;
    model_load_range(&engine->model, options->model_dir, begin, end, 0);
    engine->layer_begin = (uint32_t)engine->model.layer_begin;
    engine->layer_end = (uint32_t)engine->model.layer_end;
    engine->context_tokens = options->context_tokens ? options->context_tokens : 4096u;
    engine->state_width = (uint32_t)(engine->model.c.hc_mult * engine->model.c.hidden);
    pthread_mutex_init(&engine->run_lock, NULL);

    memset(capabilities, 0, sizeof(*capabilities));
    capabilities->struct_size = (uint32_t)sizeof(*capabilities);
    capabilities->abi_version = COLI_SEGMENT_ABI_VERSION;
    capabilities->flags = COLI_SEGMENT_CAP_SNAPSHOT | COLI_SEGMENT_CAP_RANGE_NATIVE |
                          COLI_SEGMENT_CAP_MULTI_SESSION | COLI_SEGMENT_CAP_CPU;
    coli_segment_capability_string(capabilities->engine_id,
                                   sizeof(capabilities->engine_id), "glm53");
    coli_segment_capability_string(capabilities->state_schema,
                                   sizeof(capabilities->state_schema),
                                   "glm53/mla-latent-kda-conv-dsa-f32-v1");
    /* Ogni leva che cambia i numeri deve comparire qui: due ospiti costruiti
     * diversamente si scambierebbero snapshot incompatibili in silenzio. */
    snprintf(capabilities->numeric_class, sizeof(capabilities->numeric_class),
             "glm53/q%d-i4g64-experts/f32/cpu-v1", glm53_dense_bits());
    capabilities->state_dtype = COLI_SEGMENT_DTYPE_F32;
    capabilities->state_width = engine->state_width;
    capabilities->max_batch_rows = engine->context_tokens;
    capabilities->max_context_tokens = engine->context_tokens;
    /* Il totale del modello, non quanti ne possiede questo segment: il
     * runtime ci confronta layer_end, che e' un indice assoluto. */
    capabilities->num_layers = (uint32_t)engine->model.c.n_layers;
    *engine_impl = engine;
    return 0;
}

static void glm53_segment_engine_destroy(void *engine_impl) {
    Glm53SegmentEngine *engine = (Glm53SegmentEngine *)engine_impl;
    if (!engine) return;
    pthread_mutex_destroy(&engine->run_lock);
    model_release(&engine->model);
    free(engine);
}

static int glm53_segment_session_create(void *engine_impl, void **session_impl,
                                        const ColiSegmentSessionOptions *options,
                                        char *error, size_t error_size) {
    Glm53SegmentEngine *engine = (Glm53SegmentEngine *)engine_impl;
    if (!engine || !session_impl)
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 Segment session needs an engine");
    Glm53SegmentSession *session = calloc(1, sizeof(*session));
    if (!session)
        return coli_segment_adapter_error(error, error_size,
                                          "out of memory creating a GLM-5.3 session");
    session->engine = engine;
    session->context_tokens = (options && options->context_tokens)
                              ? options->context_tokens : engine->context_tokens;
    if (session->context_tokens > engine->context_tokens)
        session->context_tokens = engine->context_tokens;
    session->session = session_open(&engine->model, (int)session->context_tokens);
    session->position = 0;
    *session_impl = session;
    return 0;
}

static void glm53_segment_session_destroy(void *session_impl) {
    Glm53SegmentSession *session = (Glm53SegmentSession *)session_impl;
    if (!session) return;
    session_close(&session->engine->model, session->session);
    free(session);
}

static int glm53_segment_session_run(void *session_impl,
                                     const ColiSegmentRunRequest *request,
                                     char *error, size_t error_size) {
    Glm53SegmentSession *session = (Glm53SegmentSession *)session_impl;
    if (!session || !request)
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 Segment run needs a request");
    if (request->position != session->position)
        return coli_segment_adapter_error(
            error, error_size, "GLM-5.3 Segment requires contiguous positions");
    if (request->should_cancel && request->should_cancel(request->cancel_user_data))
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 Segment run cancelled");
    Glm53SegmentEngine *engine = session->engine;
    const size_t width = engine->state_width;
    size_t cells;
    if (coli_segment_size_mul(request->rows, width, &cells))
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 boundary state overflows");
    if (request->input_bytes < cells * sizeof(float) ||
        request->output_bytes < cells * sizeof(float))
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 Segment buffers are too small");
    if (session->position + request->rows > session->context_tokens)
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 Segment context is full");

    float *streams = malloc(cells * sizeof(float));
    float *next = malloc(cells * sizeof(float));
    if (!streams || !next) {
        free(streams); free(next);
        return coli_segment_adapter_error(error, error_size,
                                          "out of memory running GLM-5.3 Segment");
    }
    memcpy(streams, request->input, cells * sizeof(float));

    pthread_mutex_lock(&engine->run_lock);
    float *result = run_layers(&engine->model, session->session, streams, next,
                               (int)request->rows, (int)session->position,
                               (int)engine->layer_begin, (int)engine->layer_end);
    session->session->filled = (int)(session->position + request->rows);
    pthread_mutex_unlock(&engine->run_lock);

    memcpy(request->output, result, cells * sizeof(float));
    free(streams); free(next);
    session->position += request->rows;
    return 0;
}

static int glm53_segment_session_snapshot(void *session_impl,
                                          ColiSegmentWriteFn write_fn,
                                          void *write_user_data,
                                          char *error, size_t error_size) {
    Glm53SegmentSession *session = (Glm53SegmentSession *)session_impl;
    if (!session || !write_fn)
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 Segment snapshot needs a sink");
    ColiSegmentStateSpan spans[GLM53_SEGMENT_MAX_SPANS];
    const size_t count = glm53_segment_spans(session->engine, session, spans,
                                             GLM53_SEGMENT_MAX_SPANS);
    size_t bytes = 0;
    if (coli_segment_spans_size(spans, count, &bytes))
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 Segment state overflows");
    ColiSegmentSnapshotHeader header;
    coli_segment_snapshot_header_init(&header, "glm53", session->engine->layer_begin,
                                      session->engine->layer_end,
                                      session->context_tokens, session->position,
                                      bytes,
                                      coli_segment_spans_hash(spans, count));
    if (coli_segment_stream_write(write_fn, write_user_data, &header, sizeof(header),
                                  error, error_size))
        return -1;
    return coli_segment_spans_write(spans, count, write_fn, write_user_data,
                                    error, error_size);
}

static int glm53_segment_session_restore(void *session_impl,
                                         ColiSegmentReadFn read_fn,
                                         void *read_user_data,
                                         char *error, size_t error_size) {
    Glm53SegmentSession *session = (Glm53SegmentSession *)session_impl;
    if (!session || !read_fn)
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 Segment restore needs a source");
    ColiSegmentStateSpan spans[GLM53_SEGMENT_MAX_SPANS];
    const size_t count = glm53_segment_spans(session->engine, session, spans,
                                             GLM53_SEGMENT_MAX_SPANS);
    size_t bytes = 0;
    if (coli_segment_spans_size(spans, count, &bytes))
        return coli_segment_adapter_error(error, error_size,
                                          "GLM-5.3 Segment state overflows");
    ColiSegmentSnapshotHeader header;
    if (coli_segment_stream_read(read_fn, read_user_data, &header, sizeof(header),
                                 error, error_size))
        return -1;
    if (coli_segment_snapshot_header_valid(&header, "glm53",
                                           session->engine->layer_begin,
                                           session->engine->layer_end,
                                           session->context_tokens, bytes,
                                           error, error_size))
        return -1;
    if (coli_segment_spans_restore(spans, count, header.payload_hash, read_fn,
                                   read_user_data, error, error_size))
        return -1;
    session->position = header.position;
    session->session->filled = (int)header.position;
    return 0;
}

static const ColiSegmentAdapter glm53_segment_adapter = {
    sizeof(ColiSegmentAdapter), COLI_SEGMENT_ABI_VERSION, "glm53",
    glm53_segment_engine_open, glm53_segment_engine_destroy,
    glm53_segment_session_create, glm53_segment_session_destroy,
    glm53_segment_session_run, glm53_segment_session_snapshot,
    glm53_segment_session_restore, {0}
};

int coli_glm53_segment_adapter_register(void) {
    return coli_segment_adapter_register(&glm53_segment_adapter);
}
#endif /* COLI_SEGMENT_ADAPTER */

/* ================= edge adapter =================
 *
 * I due capi della catena: da una parte i token diventano stato, dall'altra lo
 * stato torna token. In mezzo ci sono i segment, che di token non sanno nulla.
 *
 * Qui servono l'embedding, la norma finale, la testa e il tokenizzatore, e NON
 * serve nessun layer: si carica esattamente quello.
 */
#ifdef COLI_EDGE_ADAPTER
#include "edge_runtime.h"
#include "edge_adapters.h"
#include "edge_adapter_internal.h"

typedef struct {
    GModel model;
    Tok tokenizer;
    int has_tokenizer;
    uint32_t state_width;
} Glm53EdgeEngine;

static int glm53_edge_engine_open(void **engine_impl,
                                  ColiEdgeCapabilities *capabilities,
                                  const ColiEdgeEngineOptions *options,
                                  char *error, size_t error_size) {
    if (!engine_impl || !capabilities || !options || !options->model_dir)
        return coli_edge_adapter_error(error, error_size,
                                       "GLM-5.3 Edge needs a model directory");
    Glm53EdgeEngine *engine = calloc(1, sizeof(*engine));
    if (!engine)
        return coli_edge_adapter_error(error, error_size,
                                       "out of memory opening GLM-5.3 Edge");
    /* Nessun layer: i capi della catena non ne eseguono. */
    model_load_range(&engine->model, options->model_dir, 0, 0, 1);
    engine->state_width = (uint32_t)(engine->model.c.hc_mult * engine->model.c.hidden);

    char path[1024];
    snprintf(path, sizeof(path), "%s/tokenizer.json", options->model_dir);
    FILE *probe = fopen(path, "rb");
    if (probe) {
        fclose(probe);
        tok_load(&engine->tokenizer, path);
        engine->has_tokenizer = 1;
    }

    memset(capabilities, 0, sizeof(*capabilities));
    capabilities->struct_size = (uint32_t)sizeof(*capabilities);
    capabilities->abi_version = COLI_EDGE_ABI_VERSION;
    /* Le bandiere devono corrispondere ai puntatori che l'adapter fornisce:
     * il runtime rifiuta chi dichiara meno o piu' di quello che ha. Il
     * tokenizzatore puo' mancare in un checkpoint di sola matematica. */
    capabilities->flags = COLI_EDGE_CAP_CPU | COLI_EDGE_CAP_GREEDY |
                          COLI_EDGE_CAP_LOGITS;
    if (engine->has_tokenizer)
        capabilities->flags |= COLI_EDGE_CAP_TOKENIZE | COLI_EDGE_CAP_DETOKENIZE;
    coli_edge_capability_string(capabilities->engine_id,
                                sizeof(capabilities->engine_id), "glm53");
    coli_edge_capability_string(capabilities->state_schema,
                                sizeof(capabilities->state_schema),
                                "glm53/mla-latent-kda-conv-dsa-f32-v1");
    snprintf(capabilities->numeric_class, sizeof(capabilities->numeric_class),
             "glm53/q%d-i4g64-experts/f32/cpu-v1", glm53_dense_bits());
    coli_edge_capability_string(capabilities->tokenizer_class,
                                sizeof(capabilities->tokenizer_class),
                                engine->has_tokenizer ? "glm53/bpe" : "none");
    capabilities->state_dtype = COLI_EDGE_DTYPE_F32;
    capabilities->state_width = engine->state_width;
    capabilities->vocab_size = (uint32_t)engine->model.c.vocab;
    capabilities->max_batch_rows = 1024;
    capabilities->max_context_tokens = 0;   /* lo decide il chiamante */
    capabilities->num_layers = (uint32_t)engine->model.c.n_layers;
    capabilities->bos_token_id = -1;
    capabilities->eos_token_id = -1;
    *engine_impl = engine;
    return 0;
}

static void glm53_edge_engine_destroy(void *engine_impl) {
    Glm53EdgeEngine *engine = (Glm53EdgeEngine *)engine_impl;
    if (!engine) return;
    if (engine->has_tokenizer) tok_free(&engine->tokenizer);
    model_release(&engine->model);
    free(engine);
}

static int glm53_edge_tokenize(void *engine_impl, const char *text,
                               size_t text_bytes, int32_t *token_ids,
                               size_t token_capacity, size_t *token_count,
                               char *error, size_t error_size) {
    Glm53EdgeEngine *engine = (Glm53EdgeEngine *)engine_impl;
    if (!engine || !engine->has_tokenizer)
        return coli_edge_adapter_error(error, error_size,
                                       "this GLM-5.3 checkpoint carries no tokenizer");
    if (!text || !token_count || text_bytes > (size_t)INT_MAX)
        return coli_edge_adapter_error(error, error_size,
                                       "GLM-5.3 Edge tokenize got bad arguments");
    /* Giro di dimensionamento: il chiamante chiede quanti token servono prima
     * di allocare, e passa un buffer vuoto. Va risposto, non rifiutato.
     * Il tetto e' un token per byte, che con un vocabolario a livello di byte
     * e' il caso peggiore vero e non una stima. */
    const int ceiling = (int)text_bytes + 1;
    const int room = (token_ids && token_capacity) ? (int)token_capacity : ceiling;
    int *scratch = malloc((size_t)(room > 0 ? room : 1) * sizeof(int));
    if (!scratch)
        return coli_edge_adapter_error(error, error_size,
                                       "out of memory tokenizing");
    const int produced = tok_encode(&engine->tokenizer, text, (int)text_bytes,
                                    scratch, room);
    if (token_ids && token_capacity)
        for (int i = 0; i < produced && (size_t)i < token_capacity; i++)
            token_ids[i] = (int32_t)scratch[i];
    free(scratch);
    *token_count = (size_t)produced;
    return 0;
}

static int glm53_edge_detokenize(void *engine_impl, const int32_t *token_ids,
                                 size_t token_count, char *text,
                                 size_t text_capacity, size_t *text_bytes,
                                 char *error, size_t error_size) {
    Glm53EdgeEngine *engine = (Glm53EdgeEngine *)engine_impl;
    if (!engine || !engine->has_tokenizer)
        return coli_edge_adapter_error(error, error_size,
                                       "this GLM-5.3 checkpoint carries no tokenizer");
    if (!token_ids || !text_bytes || token_count > (size_t)INT_MAX)
        return coli_edge_adapter_error(error, error_size,
                                       "GLM-5.3 Edge detokenize got bad arguments");
    int *scratch = malloc(token_count ? token_count * sizeof(int) : sizeof(int));
    if (!scratch)
        return coli_edge_adapter_error(error, error_size,
                                       "out of memory detokenizing");
    for (size_t i = 0; i < token_count; i++) scratch[i] = (int)token_ids[i];
    /* Anche qui il primo giro puo' essere solo per la misura. Un token del
     * vocabolario piu' lungo limita quanto puo' venire fuori. */
    char *sink = NULL;
    size_t room = text_capacity;
    if (!text || !text_capacity) {
        room = token_count * 512u + 1u;
        sink = malloc(room);
        if (!sink) {
            free(scratch);
            return coli_edge_adapter_error(error, error_size,
                                           "out of memory detokenizing");
        }
    }
    const int written = tok_decode(&engine->tokenizer, scratch, (int)token_count,
                                   sink ? sink : text, (int)room);
    free(scratch);
    free(sink);
    *text_bytes = (size_t)written;
    return 0;
}

/* Token -> stato iniziale: l'embedding entra replicato in ognuno degli
 * hc_mult flussi residui, che e' esattamente come parte il passaggio. */
static int glm53_edge_embed(void *engine_impl, const ColiEdgeEmbedRequest *request,
                            char *error, size_t error_size) {
    Glm53EdgeEngine *engine = (Glm53EdgeEngine *)engine_impl;
    if (!engine || !request || !request->token_ids || !request->output)
        return coli_edge_adapter_error(error, error_size,
                                       "GLM-5.3 Edge embed got bad arguments");
    const Cfg *c = &engine->model.c;
    const size_t width = engine->state_width;
    if (request->output_bytes < (size_t)request->rows * width * sizeof(float))
        return coli_edge_adapter_error(error, error_size,
                                       "GLM-5.3 Edge embed output is too small");
    float *output = (float *)request->output;
    for (uint32_t row = 0; row < request->rows; row++) {
        const int32_t token = request->token_ids[row];
        if (token < 0 || token >= c->vocab)
            return coli_edge_adapter_error(error, error_size,
                                           "GLM-5.3 token ID is out of range");
        const float *source = engine->model.embed + (size_t)token * c->hidden;
        float *state = output + (size_t)row * width;
        for (int h = 0; h < c->hc_mult; h++)
            memcpy(state + (size_t)h * c->hidden, source,
                   (size_t)c->hidden * sizeof(float));
    }
    return 0;
}

/* Lo stato finale come logit interi, senza scegliere.
 *
 * E' la stessa trasformazione di glm53_edge_select fino all'ultimo passo: chi
 * vuole campionare a modo suo ha bisogno della distribuzione, non del vincitore,
 * e temperatura e generatore sono politica di chi serve, non matematica del
 * modello. Le due funzioni condividono la chiusura proprio perche' non possano
 * scostarsi: un argmax che guardasse numeri diversi da questi darebbe un token
 * che la distribuzione non spiega. */
static int glm53_edge_final(const Glm53EdgeEngine *engine, const float *streams,
                            float *logits, float *collapsed, float *normed) {
    const Cfg *c = &engine->model.c;
    const int H = c->hc_mult;
    const int D = c->hidden;
    for (int d = 0; d < D; d++) {
        float sum = 0.0f;
        for (int h = 0; h < H; h++) sum += streams[(size_t)h * D + d];
        collapsed[d] = sum / H;
    }
    rms(normed, collapsed, engine->model.final_norm, D, c->eps);
    mv(logits, &engine->model.head, normed);
    return 0;
}

static int glm53_edge_logits(void *engine_impl, const ColiEdgeLogitsRequest *request,
                             char *error, size_t error_size) {
    Glm53EdgeEngine *engine = (Glm53EdgeEngine *)engine_impl;
    if (!engine || !request || !request->input || !request->logits)
        return coli_edge_adapter_error(error, error_size,
                                       "GLM-5.3 Edge logits got bad arguments");
    const Cfg *c = &engine->model.c;
    const size_t width = engine->state_width;
    if (request->input_bytes < (size_t)request->rows * width * sizeof(float) ||
        request->logits_capacity < (size_t)request->rows * (size_t)c->vocab)
        return coli_edge_adapter_error(error, error_size,
                                       "GLM-5.3 Edge logits buffers are too small");
    float *collapsed = malloc((size_t)c->hidden * sizeof(float));
    float *normed = malloc((size_t)c->hidden * sizeof(float));
    if (!collapsed || !normed) {
        free(collapsed); free(normed);
        return coli_edge_adapter_error(error, error_size, "out of memory for logits");
    }
    const float *input = (const float *)request->input;
    for (uint32_t row = 0; row < request->rows; row++) {
        if (request->should_cancel &&
            request->should_cancel(request->cancel_user_data)) {
            free(collapsed); free(normed);
            return coli_edge_adapter_error(error, error_size,
                                           "GLM-5.3 Edge logits cancelled");
        }
        glm53_edge_final(engine, input + (size_t)row * width,
                         request->logits + (size_t)row * c->vocab, collapsed, normed);
    }
    free(collapsed); free(normed);
    return 0;
}

/* Stato finale -> token. I flussi si richiudono con una media NON pesata, poi
 * la norma finale e la testa: le stesse tre righe con cui finisce il
 * passaggio, perche' un capo che chiudesse diversamente darebbe token diversi
 * dallo stesso stato. */
static int glm53_edge_select(void *engine_impl, const ColiEdgeSelectRequest *request,
                             char *error, size_t error_size) {
    Glm53EdgeEngine *engine = (Glm53EdgeEngine *)engine_impl;
    if (!engine || !request || !request->input || !request->token_ids)
        return coli_edge_adapter_error(error, error_size,
                                       "GLM-5.3 Edge select got bad arguments");
    const Cfg *c = &engine->model.c;
    const int D = c->hidden;
    const size_t width = engine->state_width;
    if (request->input_bytes < (size_t)request->rows * width * sizeof(float) ||
        request->token_capacity < request->rows)
        return coli_edge_adapter_error(error, error_size,
                                       "GLM-5.3 Edge select buffers are too small");
    float *collapsed = malloc((size_t)D * sizeof(float));
    float *normed = malloc((size_t)D * sizeof(float));
    float *logits = malloc((size_t)c->vocab * sizeof(float));
    if (!collapsed || !normed || !logits) {
        free(collapsed); free(normed); free(logits);
        return coli_edge_adapter_error(error, error_size,
                                       "out of memory selecting");
    }
    const float *input = (const float *)request->input;
    for (uint32_t row = 0; row < request->rows; row++) {
        if (request->should_cancel &&
            request->should_cancel(request->cancel_user_data)) {
            free(collapsed); free(normed); free(logits);
            return coli_edge_adapter_error(error, error_size,
                                           "GLM-5.3 Edge select cancelled");
        }
        glm53_edge_final(engine, input + (size_t)row * width, logits, collapsed, normed);
        const int best = argmax(logits, c->vocab);
        request->token_ids[row] = (int32_t)best;
        if (request->scores && request->score_capacity > row)
            request->scores[row] = logits[best];
    }
    free(collapsed); free(normed); free(logits);
    return 0;
}

static const ColiEdgeAdapter glm53_edge_adapter = {
    sizeof(ColiEdgeAdapter), COLI_EDGE_ABI_VERSION, "glm53",
    glm53_edge_engine_open, glm53_edge_engine_destroy,
    glm53_edge_tokenize, glm53_edge_detokenize,
    glm53_edge_embed, glm53_edge_select, glm53_edge_logits, {0}
};

int coli_glm53_edge_adapter_register(void) {
    return coli_edge_adapter_register(&glm53_edge_adapter);
}
#endif /* COLI_EDGE_ADAPTER */
