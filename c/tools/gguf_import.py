#!/usr/bin/env python3
"""Turn a GGUF model into a colibri model directory, without re-quantizing.

Two modes, both lossless (the ggml blocks are used or copied as they are):

  link  (default)  the directory holds config.json, tokenizer.json, the chat
                   template and gguf.json, which points at the GGUF where it
                   already is. No weight is copied: the engine reads the file
                   in place.
  copy             the same, plus model.colibri.gguf: every dense tensor copied
                   byte for byte, and each layer's routed experts re-laid out
                   one expert per 4 KiB-aligned slot, gate | up | down
                   contiguous, so an expert is ONE aligned read instead of
                   three scattered ones. The original metadata is copied
                   verbatim; colibri.* keys describe the new layout. Every
                   architecture with routed experts but qwen4exp (whose engine
                   reads its GGUF in place only).

Either way the directory is an ordinary colibri model: `coli chat`, `coli
serve`, `coli web` and the planner treat it like any other.

Supported architectures: qwen35moe (Qwen3.5 / Qwen3.6 MoE -> qwen36 engine), qwen35 (their
dense models -> qwen36 engine), qwen3moe (Qwen3 MoE, Qwen3-Coder -> qwen36 engine), qwen3 (the dense
Qwen3 -> qwen36 engine), flint (Flint -> qwen36 engine), muse-spark (Muse Spark Open -> qwen36
engine), lfm3 (LFM3-VL's text model -> qwen36 engine), qwen4exp (Qwen3.8-Flash-Next -> qwen38 engine), deepseek4 (DeepSeek V4
Flash -> deepseek_v4 engine), inkling (Inkling -> inkling engine), inkling2 (Inkling-2-Small and
unsloth's Inkling-2-Mini files -> inkling engine), inkling2_loop (Inkling-2-Mini as mainline llama.cpp
lays it out, unsloth's Mainline_Support files -> inkling engine), glm5-next (GLM-5.3-Flash ->
glm53 engine), glm-dsa (GLM-5.2 / GLM-5.3 -> colibri engine), mimo2 (MiMo-V2.6 -> mimo engine),
deepseek41 (DeepSeek V4.1 Flash, files with the config whole and the published K-quant and IQ ones ->
deepseek_v41 engine), olmoe (OLMoE -> olmoe engine). Qwen-Image-2.1's denoiser (unsloth's GGUFs, no
metadata: recognized by its tensors -> qwenimage engine), with a Qwen3-VL-8B-Instruct GGUF as its
text encoder (--text-encoder) and the VAE's safetensors (--vae).

Usage:
  python3 tools/gguf_import.py MODEL.gguf OUT_DIR [--mode link|copy]
  (MODEL may be the first part of a split model: NAME-00001-of-000NN.gguf)
  python3 tools/gguf_import.py qwen-image-2.1-Q4_K_M.gguf OUT_DIR \
          [--text-encoder Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf] [--vae qwen_image_2.1_vae_bf16.safetensors]
"""
import argparse
import json
import math
import os
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_reader import GGUFReader, GGUFError  # noqa: E402

LAYOUT = "expert-packed-v1"
ALIGN = 4096
T_UINT32, T_STRING, T_ARRAY, T_UINT64 = 4, 8, 9, 10
GGML_I8 = 24


# ------------------------------------------------------------------ reading
def ngram_tables(first):
    """The n-gram tables beside a split model's first part or in its ngram/ folder (*ngram*.gguf)."""
    folder = Path(first).parent
    found = {p.resolve() for d in (folder, folder / "ngram") if d.is_dir() for p in d.glob("*ngram*.gguf")}
    return sorted(found)


def link_ngram_part(part, tables):
    """ISTA-DASLab's Qwen4 GGUFs ship the n-gram table, the last part of a build in llama.cpp's Qwen4
    layout, once for every build (ngram/*-ngram-BF16.gguf or -Q8_0.gguf) and ask for it to be linked
    under the build's part name. With the part missing and one table there (two: the BF16 one, the
    precision of the checkpoint), it is linked so; the engines open the parts by their names."""
    if not tables:
        return None
    pick = tables[0] if len(tables) == 1 else next((t for t in tables if "bf16" in t.name.lower()), None)
    if pick is None:
        return None
    try:
        os.link(pick, part)            # the same volume: no copy, and no privilege asked on Windows
    except OSError:
        try:
            os.symlink(pick, part)
        except OSError as e:
            print(f"[gguf] could not link {pick.name} as {part.name} in {part.parent}: {e}. "
                  f"A folder on exFAT or FAT takes neither hard links nor symlinks: link or copy the table "
                  f"to that name by hand, or put the model on a disk that does.", file=sys.stderr)
            return None
    print(f"[gguf] {part.name}: the n-gram table {pick.name} linked under the part's name"
          + (f" (of {len(tables)} tables, the BF16 one)" if len(tables) > 1 else ""), file=sys.stderr)
    return pick


def split_parts(path):
    """[path] or every part of a NAME-00001-of-000NN.gguf split, in order."""
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", str(path))
    if not m or int(m.group(2)) != 1:
        return [Path(path)]
    n = int(m.group(3))
    parts = [Path(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]
    missing = [p for p in parts if not p.is_file()]
    if missing == parts[-1:] and n > 1:   # only the last part: an n-gram table shipped apart
        link_ngram_part(parts[-1], ngram_tables(parts[0]))
    missing = [str(p) for p in parts if not p.is_file()]
    if missing:
        sys.exit(f"split model is incomplete, missing: {', '.join(missing)}")
    return parts


def open_model(path, header_only=False):
    parts = split_parts(path)
    readers = [GGUFReader(str(p), header_only=header_only) for p in parts]
    meta = readers[0].metadata
    tensors = {}
    for i, r in enumerate(readers):
        for t in r.tensors:
            if t["name"] in tensors:
                sys.exit(f"tensor {t['name']} appears in two parts")
            tensors[t["name"]] = dict(t, part=i)
    return parts, readers, meta, tensors


def kv_section(path):
    """Byte range of the metadata key/values in one GGUF file, plus the counts.
    Used to copy the metadata verbatim, types included."""
    with open(path, "rb") as f:
        head = f.read(24)
        if head[:4] != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        version, n_t, n_kv = struct.unpack("<IQQ", head[4:24])
        pos = 24
        f.seek(pos)

        def rd(n):
            nonlocal pos
            b = f.read(n)
            if len(b) != n:
                sys.exit(f"{path}: truncated metadata")
            pos += n
            return b

        def skip_value(t):
            size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t in size:
                rd(size[t])
            elif t == T_STRING:
                (n,) = struct.unpack("<Q", rd(8)); rd(n)
            elif t == T_ARRAY:
                et, n = struct.unpack("<IQ", rd(12))
                if et in size:
                    rd(size[et] * n)
                else:
                    for _ in range(n):
                        skip_value(et)
            else:
                sys.exit(f"{path}: unknown metadata type {t}")

        for _ in range(n_kv):
            (kl,) = struct.unpack("<Q", rd(8)); rd(kl)
            (t,) = struct.unpack("<I", rd(4))
            skip_value(t)
        end = pos
        f.seek(24)
        return f.read(end - 24), n_kv, version


# --------------------------------------------------------- architecture
def qwen35moe_config(meta, tensors, overrides=None):
    p = "qwen35moe."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0))
    layers = int(need("block_count")) - n_mtp
    interval = int(meta.get(p + "full_attention_interval", 4))
    head_dim = int(need("attention.key_length"))
    rope_n = int(meta.get(p + "rope.dimension_count", head_dim // 4))
    vh, kh = int(need("ssm.time_step_rank")), int(need("ssm.group_count"))
    inner = int(need("ssm.inner_size"))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    vocab = int(emb["dims"][1])
    theta = float(meta.get(p + "rope.freq_base", 10000000.0))
    cfg = {
        "model_type": "qwen3_5_moe_text",
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "num_attention_heads": int(need("attention.head_count")),
        # Ollama's converter writes head_count_kv per layer (0 on the DeltaNet layers): the attention layers' value
        "num_key_value_heads": max(int(v) for v in need("attention.head_count_kv")) if isinstance(need("attention.head_count_kv"), list) else int(need("attention.head_count_kv")),
        "head_dim": head_dim,
        "num_experts": int(need("expert_count")),
        "num_experts_per_tok": int(need("expert_used_count")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "shared_expert_intermediate_size": int(meta.get(p + "expert_shared_feed_forward_length", need("expert_feed_forward_length"))),
        "vocab_size": vocab,
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-6)),
        "max_position_embeddings": int(meta.get(p + "context_length", 262144)),
        "partial_rotary_factor": rope_n / head_dim,
        "rope_parameters": {"rope_type": "default", "rope_theta": theta, "partial_rotary_factor": rope_n / head_dim},
        "linear_conv_kernel_dim": int(need("ssm.conv_kernel")),
        "linear_key_head_dim": int(need("ssm.state_size")),
        "linear_value_head_dim": inner // vh,
        "linear_num_key_heads": kh,
        "linear_num_value_heads": vh,
        "layer_types": ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(layers)],
        "full_attention_interval": interval,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
    }
    return cfg, layers


def qwen35_config(meta, tensors, overrides=None):
    """A dense model of the Qwen3.5 family (llama.cpp's qwen35: Qwen3.5 0.8B to 27B, Qwen3.8 27B)
    as the qwen36 engine's config.json: the qwen35moe layout with an MLP instead of experts,
    and the embedding tied to the head when the file has no output.weight."""
    p = "qwen35."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    moe_like = {(("qwen35moe." + k[len(p):]) if k.startswith(p) else k): v for k, v in meta.items()}
    moe_like.setdefault("qwen35moe.expert_count", 1)
    moe_like.setdefault("qwen35moe.expert_used_count", 1)
    moe_like.setdefault("qwen35moe.expert_feed_forward_length", int(need("feed_forward_length")))
    cfg, layers = qwen35moe_config(moe_like, tensors, overrides)
    for k in ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"):
        cfg.pop(k, None)
    cfg.update({"model_type": "qwen3_5_text", "architectures": ["Qwen3_5ForCausalLM"],
                "intermediate_size": int(need("feed_forward_length")),
                "tie_word_embeddings": "output.weight" not in tensors})
    return cfg, layers


def qwen3moe_config(meta, tensors, overrides=None):
    """Qwen3 MoE (llama.cpp's qwen3moe: Qwen3-30B-A3B, Qwen3-Coder) as the qwen36 engine's
    config.json: every layer attention, no shared expert, no output gate, full rotary."""
    p = "qwen3moe."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    # written when the config names head_dim; else the width split over the heads
    head_dim = int(meta.get(p + "attention.key_length", int(need("embedding_length")) // int(need("attention.head_count"))))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    cfg = {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "num_attention_heads": int(need("attention.head_count")),
        "num_key_value_heads": int(need("attention.head_count_kv")),
        "head_dim": head_dim,
        "num_experts": int(need("expert_count")),
        "num_experts_per_tok": int(need("expert_used_count")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "intermediate_size": int(meta.get(p + "feed_forward_length", need("expert_feed_forward_length"))),
        "norm_topk_prob": True,
        "vocab_size": int(emb["dims"][1]),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-6)),
        "max_position_embeddings": int(meta.get(p + "context_length", 262144)),
        "rope_theta": float(meta.get(p + "rope.freq_base", 1000000.0)),
        "layer_types": ["full_attention"] * layers,
        "tie_word_embeddings": "output.weight" not in tensors,
        "hidden_act": "silu",
    }
    return cfg, layers


def qwen3_config(meta, tensors, overrides=None):
    """The dense Qwen3 (llama.cpp's qwen3: Qwen3 0.6B to 32B) as the qwen36 engine's config.json:
    qwen3moe's layers with one MLP of feed_forward_length each."""
    p = "qwen3."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    moe_like = {(("qwen3moe." + k[len(p):]) if k.startswith(p) else k): v for k, v in meta.items()}
    moe_like.setdefault("qwen3moe.expert_count", 1)
    moe_like.setdefault("qwen3moe.expert_used_count", 1)
    moe_like.setdefault("qwen3moe.expert_feed_forward_length", int(need("feed_forward_length")))
    cfg, layers = qwen3moe_config(moe_like, tensors, overrides)
    for k in ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "norm_topk_prob"):
        cfg.pop(k, None)
    cfg.update({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
                "intermediate_size": int(need("feed_forward_length"))})
    return cfg, layers


def flint_config(meta, tensors, overrides=None):
    """Flint (llama.cpp's flint: RecursiveSI/flint) as the qwen36 engine's config.json, in the
    release's own form: qwen3moe's layers with a sink per head, sliding-window layers, layers
    without RoPE, dense layers in front and sigmoid routing beside an ungated shared expert."""
    p = "flint."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    head_dim = int(meta.get(p + "attention.key_length", int(need("embedding_length")) // int(need("attention.head_count"))))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    if int(meta.get(p + "expert_gating_func", 2)) != 2:
        sys.exit(f"GGUF {p}expert_gating_func {meta.get(p + 'expert_gating_func')}: Flint routes by sigmoid (2)")
    sliding = list(need("attention.sliding_window_pattern"))
    rope = list(need("attention.rope_pattern"))
    if len(sliding) != layers or len(rope) != layers:
        sys.exit(f"GGUF {p}attention patterns: {len(sliding)} and {len(rope)} entries for {layers} layers")
    lead = int(meta.get(p + "leading_dense_block_count", 0))
    cfg = {
        "model_type": "flint",
        "architectures": ["FlintForCausalLM"],
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "num_attention_heads": int(need("attention.head_count")),
        "num_key_value_heads": int(need("attention.head_count_kv")),
        "head_dim": head_dim,
        "num_experts": int(need("expert_count")),
        "num_experts_per_tok": int(need("expert_used_count")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "shared_expert_intermediate_size": int(need("expert_shared_feed_forward_length")),
        "intermediate_size": int(meta.get(p + "feed_forward_length", 0)),
        "mlp_only_layers": list(range(lead)),
        "norm_topk_prob": True,
        "router_score_function": "sigmoid",
        "vocab_size": int(emb["dims"][1]),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-6)),
        "max_position_embeddings": int(meta.get(p + "context_length", 262144)),
        "rope_theta": float(meta.get(p + "rope.freq_base", 10000.0)),
        "sliding_window": int(need("attention.sliding_window")),
        "layer_types": ["sliding_attention" if s_ else "full_attention" for s_ in sliding],
        "no_rope_layer_indices": [i for i, r in enumerate(rope) if not r],
        "softmax_type": "learnable",
        "tie_word_embeddings": "output.weight" not in tensors,
        "hidden_act": "silu",
    }
    return cfg, layers


def muse_config(meta, tensors, overrides=None):
    """Muse Spark (the GGUF arch muse-spark: meta-models/Muse-Spark-Open) as the qwen36 engine's
    config.json: the text model's keys, flat. The engine reads everything from the GGUF; this
    is what coli's planner, doctor and gateway read (the window, the experts, the KV)."""
    p = "muse-spark."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    if int(meta.get(p + "expert_gating_func", 2)) != 2:
        sys.exit(f"GGUF {p}expert_gating_func {meta.get(p + 'expert_gating_func')}: Muse Spark routes by sigmoid (2)")
    sliding = list(need("attention.sliding_window_pattern"))
    if len(sliding) != layers:
        sys.exit(f"GGUF {p}attention.sliding_window_pattern: {len(sliding)} entries for {layers} layers")
    theta = float(meta.get(p + "rope.freq_base", 500000.0))
    cfg = {
        "model_type": "muse_spark",
        "architectures": ["MuseSparkForConditionalGeneration"],
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "num_attention_heads": int(need("attention.head_count")),
        "num_key_value_heads": int(need("attention.head_count_kv")),
        "head_dim": int(need("attention.key_length")),
        "num_experts": int(need("expert_count")),
        "num_experts_per_tok": int(need("expert_used_count")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "moe_hidden_size": int(need("moe_latent_size")),
        "intermediate_size": int(meta.get(p + "feed_forward_length", 0)),
        "vocab_size": int(emb["dims"][1]),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5)),
        "post_norm_eps": float(meta.get(p + "post_norm_epsilon", 1e-8)),
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "rope_theta": theta,
        "sliding_window": int(need("attention.sliding_window")),
        # the sliding layers take RoPE, the full ones none (the release's layer_rope_theta)
        "layer_types": ["sliding_attention" if s_ else "full_attention" for s_ in sliding],
        "layer_rope_theta": [theta if s_ else 0 for s_ in sliding],
        "output_multiplier": float(need("logit_scale")),
        "final_logit_softcapping": float(meta.get(p + "final_logit_softcapping", 0.0)),
        "tie_word_embeddings": "output.weight" not in tensors,
        "hidden_act": "silu",
    }
    return cfg, layers


def muse_glimmer_config(meta, tensors, overrides=None):
    """Muse-Glimmer-1.5 (the GGUF arch muse-glimmer: meta-models/Muse-Glimmer-1.5-30B) as the
    muse_glimmer engine's config.json: the text model's keys, flat. Only the muse-glimmer.* keys
    are read (a file carrying llama.* keys alone is not one of these); the sliding layers take
    RoPE, the global ones none (NoPE), as llama.cpp's muse-glimmer.cpp lays it out."""
    p = "muse-glimmer."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    pattern = need("attention.sliding_window_pattern")
    if isinstance(pattern, (list, tuple)):
        sliding = [bool(x) for x in pattern][:layers]
    else:   # a scalar period: every period-th layer global, the rest sliding
        period = int(pattern)
        sliding = [(i + 1) % period != 0 for i in range(layers)] if period > 0 else [True] * layers
    if len(sliding) != layers:
        sys.exit(f"GGUF {p}attention.sliding_window_pattern: {len(sliding)} entries for {layers} layers")
    theta = float(need("rope.freq_base"))
    cfg = {
        "model_type": "muse_glimmer_text",
        "architectures": ["MuseGlimmerForCausalLM"],
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "num_attention_heads": int(need("attention.head_count")),
        "num_key_value_heads": int(need("attention.head_count_kv")),
        "head_dim": int(need("attention.key_length")),
        "intermediate_size": int(need("feed_forward_length")),
        "vocab_size": int(emb["dims"][1]),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5)),
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "rope_theta": theta,
        "sliding_window": int(need("attention.sliding_window")),
        # the sliding layers take RoPE, the global ones none (llama.cpp's muse-glimmer.cpp)
        "layer_types": ["sliding_attention" if s_ else "full_attention" for s_ in sliding],
        "layer_rope_theta": [theta if s_ else 0 for s_ in sliding],
        "output_multiplier": float(need("logit_scale")),
        "final_logit_softcapping": float(need("final_logit_softcapping")),
        # the QK-norm scale and the post-norm eps: the file carries them where the converter wrote
        # them, else the release's own (llama.cpp synthesizes q_norm = full(head_dim, 3.87); the
        # post-norm eps is 1e-8, distinct from the pre-norm rms_norm_eps)
        "qk_scale_factor": float(meta.get(p + "qk_scale_factor", 3.87)),
        "post_norm_eps": float(meta.get(p + "post_norm_eps", 1e-8)),
        "tie_word_embeddings": "output.weight" not in tensors,
        "hidden_act": "silu",
        "bos_token_id": meta.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": meta.get("tokenizer.ggml.eos_token_id"),
        "pad_token_id": meta.get("tokenizer.ggml.padding_token_id"),
    }
    return cfg, layers


def lfm3_config(meta, tensors, overrides=None):
    """LFM3 (the GGUF arch lfm3: LiquidAI/LFM3-VL's text model) as the qwen36 engine's config.json,
    in the checkpoint's text_config form. The engine reads everything from the GGUF; this is what
    coli's planner, doctor and gateway read (the layer kinds, the window, the conv's taps)."""
    p = "lfm3."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    kv = need("attention.head_count_kv")
    kv = list(kv) if isinstance(kv, (list, tuple)) else [int(kv)] * layers
    sliding = list(need("attention.sliding_window_pattern"))
    if len(kv) != layers or len(sliding) != layers:
        sys.exit(f"GGUF {p}attention patterns: {len(kv)} and {len(sliding)} entries for {layers} layers")
    kinds = ["conv" if not int(kv[i]) else "sliding_attention" if sliding[i] else "full_attention" for i in range(layers)]
    heads = int(need("attention.head_count"))
    head_dim = int(meta.get(p + "attention.key_length", int(need("embedding_length")) // heads))
    cfg = {
        "model_type": "lfm3",
        "architectures": ["Lfm3ForCausalLM"],
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": max(int(v) for v in kv),
        "head_dim": head_dim,
        "intermediate_size": int(need("feed_forward_length")),
        "vocab_size": int(emb["dims"][1]),
        "norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5)),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5)),
        "max_position_embeddings": int(meta.get(p + "context_length", 128000)),
        "conv_L_cache": int(need("shortconv.l_cache")),
        "sliding_window": int(need("attention.sliding_window")),
        "layer_types": kinds,
        # the full layers' partial rotation is in the file's rope_freqs, which the engine reads
        "rope_parameters": {
            "full_attention": {"rope_type": "default", "rope_theta": float(meta.get(p + "rope.freq_base", 1000000.0))},
            "sliding_attention": {"rope_type": "default", "rope_theta": float(meta.get(p + "rope.freq_base_swa", 10000.0))}},
        "use_sandwich_norm": True,
        "tie_word_embeddings": "output.weight" not in tensors,
        "hidden_act": "silu",
    }
    return cfg, layers


def deepseek4_config(meta, tensors, overrides=None):
    """DeepSeek V4 (llama.cpp's deepseek4: V4 Flash, Flash 0731, Pro) as the deepseek_v4 engine's
    config.json, the keys of the original checkpoint's (conversion/deepseek.py writes each from
    one of them). The engine reads the tensors through st_gguf.h under their checkpoint names;
    the GGUF of the model carries no MTP head (llama.cpp writes it to its own mtp-*.gguf)."""
    p = "deepseek4."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    # block_count counts the MTP blocks only where the file holds them (llama.cpp's mtp files;
    # antirez's main files say nextn_predict_layers 1 and keep the head apart): the layers are
    # the blocks with attention
    layers = sum(1 for b in range(int(need("block_count"))) if f"blk.{b}.attn_q_a.weight" in tensors)
    gating = int(meta.get(p + "expert_gating_func", 4))
    if gating != 4:
        sys.exit(f"{p}expert_gating_func {gating}: the engine routes with sqrt(softplus) (4) only")
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    clamp = meta.get(p + "swiglu_clamp_exp") or [10.0]
    ratios = [int(r) for r in need("attention.compress_ratios")]
    if len(ratios) < layers:
        sys.exit(f"{p}attention.compress_ratios has {len(ratios)} entries for {layers} layers")
    cfg = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "torch_dtype": "bfloat16",
        "expert_dtype": "fp4",
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "num_attention_heads": int(need("attention.head_count")),
        "num_key_value_heads": int(meta.get(p + "attention.head_count_kv", 1)),
        "head_dim": int(need("attention.key_length")),
        "q_lora_rank": int(need("attention.q_lora_rank")),
        "qk_rope_head_dim": int(need("rope.dimension_count")),
        "o_groups": int(need("attention.output_group_count")),
        "o_lora_rank": int(need("attention.output_lora_rank")),
        "sliding_window": int(need("attention.sliding_window")),
        "index_n_heads": int(need("attention.indexer.head_count")),
        "index_head_dim": int(need("attention.indexer.key_length")),
        "index_topk": int(need("attention.indexer.top_k")),
        "n_routed_experts": int(need("expert_count")),
        "num_experts_per_tok": int(need("expert_used_count")),
        "n_shared_experts": int(meta.get(p + "expert_shared_count", 1)),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "num_hash_layers": int(meta.get(p + "hash_layer_count", 0)),
        "num_nextn_predict_layers": 0,
        "hc_mult": int(need("hyper_connection.count")),
        "hc_sinkhorn_iters": int(need("hyper_connection.sinkhorn_iterations")),
        "vocab_size": int(emb["dims"][1]),
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-6)),
        "hc_eps": float(meta.get(p + "hyper_connection.epsilon", 1e-6)),
        "routed_scaling_factor": float(meta.get(p + "expert_weights_scale", 1.0)),
        "norm_topk_prob": bool(meta.get(p + "expert_weights_norm", True)),
        "swiglu_limit": float(clamp[0]),
        "rope_theta": float(meta.get(p + "rope.freq_base", 10000.0)),
        "compress_rope_theta": float(need("attention.compress_rope_freq_base")),
        "compress_ratios": ratios,
        "rope_scaling": {
            "type": meta.get(p + "rope.scaling.type", "yarn"),
            "factor": float(meta.get(p + "rope.scaling.factor", 1.0)),
            "original_max_position_embeddings": int(meta.get(p + "rope.scaling.original_context_length",
                                                             meta.get(p + "context_length", 65536))),
            "beta_fast": int(meta.get(p + "rope.scaling.yarn_beta_fast", 32)),
            "beta_slow": int(meta.get(p + "rope.scaling.yarn_beta_slow", 1)),
        },
        "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3", "scale_fmt": "ue8m0",
                                "quant_method": "fp8", "weight_block_size": [128, 128]},
        "tie_word_embeddings": False,
        "bos_token_id": int(meta.get("tokenizer.ggml.bos_token_id", 0)),
        "eos_token_id": int(meta.get("tokenizer.ggml.eos_token_id", 1)),
    }
    return cfg, layers


def inkling_config(meta, tensors, overrides=None):
    """Inkling (llama.cpp's inkling: Inkling-Small and the full model) as the inkling engine's
    config.json, in the shape of transformers' port (inkling_text), whose tensor names
    st_gguf.h gives the GGUF's. Local (sliding) and global layers differ in their KV heads:
    the GGUF's per-layer head_count_kv with its sliding_window_pattern gives both."""
    p = "inkling."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    local = [bool(x) for x in need("attention.sliding_window_pattern")][:layers]
    kv = need("attention.head_count_kv")
    kv = [int(x) for x in kv][:layers] if isinstance(kv, (list, tuple)) else [int(kv)] * layers
    kv_local = next((kv[i] for i in range(layers) if local[i]), kv[0])
    kv_global = next((kv[i] for i in range(layers) if not local[i]), kv[0])
    heads, head_dim = int(need("attention.head_count")), int(need("attention.key_length"))
    dense = int(meta.get(p + "dense_block_count", 0))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    vocab = int(meta.get(p + "vocab_size", emb["dims"][1]))
    eos = int(meta.get("tokenizer.ggml.eos_token_id", 200006))
    cfg = {
        "architectures": ["InklingForCausalLM"],
        "model_type": "inkling",   # the checkpoint's, which the family registry knows
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "intermediate_size": int(need("feed_forward_length")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "num_attention_heads": heads, "swa_num_attention_heads": heads,
        "num_key_value_heads": kv_global, "swa_num_key_value_heads": kv_local,
        "head_dim": head_dim, "swa_head_dim": head_dim,
        "sliding_window_size": int(need("attention.sliding_window")),
        "local_layer_ids": [i for i in range(layers) if local[i]],
        "d_rel": int(need("d_rel")), "rel_extent": int(need("rel_extent")),
        "conv_kernel_size": int(need("shortconv_kernel")), "sconv_kernel_size": int(need("shortconv_kernel")),
        "dense_mlp_idx": dense, "mlp_layer_types": ["dense"] * dense + ["sparse"] * (layers - dense),
        "n_routed_experts": int(need("expert_count")), "n_shared_experts": int(meta.get(p + "expert_shared_count", 0)),
        "num_experts_per_tok": int(need("expert_used_count")),
        "route_scale": float(meta.get(p + "expert_weights_scale", 1.0)),
        "shared_expert_sink": True,
        "logits_mup_width_multiplier": float(need("logit_scale_denom")),
        "log_scaling_n_floor": int(meta.get(p + "log_scaling_n_floor", 0)),
        "log_scaling_alpha": float(meta.get(p + "log_scaling_alpha", 0.0)),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-6)),
        "vocab_size": vocab,
        "unpadded_vocab_size": int(meta.get(p + "unpadded_vocab_size", vocab)),
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "hidden_act": "silu",
        "eos_token_id": eos, "bos_token_id": eos,
    }
    return cfg, layers


def inkling2_config(meta, tensors, overrides=None):
    """Inkling-2 (llama.cpp's inkling2: Inkling-2-Small, Inkling-2-Mini) as the inkling engine's
    config.json, in the flat shape transformers saves (inkling2_text, inkling2_loop_text): the engine
    reads every Inkling-2 tensor by the checkpoint's own names (model.llm.*), which st_gguf.h gives
    the GGUF's. A global layer every attn_res.block_size layers, from sliding_window_pattern. Two
    generations of metadata: Inkling-2-Small's files (d_rel, qk_clip_threshold, mlp_gate_softcap, ...)
    and the later one (attention.relative_length, attention.qk_clip, activation.situ_beta, ...).
    Inkling-2-Mini's loop (num_loops, loop.core_start/core_end/gate_rank): block_count counts the
    layers as they run, the loop's passes included; the checkpoint's layers are fewer."""
    p = "inkling2."
    def get(*keys, default=None):
        for k in keys:
            if (p + k) in meta: return meta[p + k]
        if default is not None: return default
        sys.exit(f"GGUF metadata lacks {p + keys[0]}")
    blocks = int(get("block_count"))
    passes = int(get("num_loops", default=1))
    ls, le = int(get("loop.core_start", default=0)), int(get("loop.core_end", default=0))
    if passes > 1 and not (0 < ls < le):
        sys.exit(f"GGUF metadata: a loop of {passes} passes over layers {ls}..{le}")
    layers = blocks - (passes - 1) * (le - ls) if passes > 1 else blocks
    if layers <= 0:
        sys.exit(f"GGUF metadata: block_count {blocks} with a loop of {passes} passes over {le - ls} layers")
    # the per-layer arrays run in application order (a loop's passes one after the other): the
    # checkpoint's layer i is application i before the loop's end, i + (passes - 1) * (end - start) after
    app = [i if passes <= 1 or i < le else i + (passes - 1) * (le - ls) for i in range(layers)]
    def per_layer(v, what):
        if not isinstance(v, (list, tuple)):
            return [v] * layers
        if len(v) >= blocks:   # longer: a drafter's layers after the model's (the arrays sliced before)
            return [v[a] for a in app]
        if len(v) == layers:
            return list(v)
        sys.exit(f"GGUF metadata: {what} has {len(v)} layers, not {layers} or {blocks}")
    local = [bool(x) for x in per_layer(get("attention.sliding_window_pattern"), "sliding_window_pattern")]
    kv = [int(x) for x in per_layer(get("attention.head_count_kv"), "head_count_kv")]
    kv_local = next((kv[i] for i in range(layers) if local[i]), kv[0])
    kv_global = next((kv[i] for i in range(layers) if not local[i]), kv[0])
    heads = get("attention.head_count")
    heads = int(heads[0]) if isinstance(heads, (list, tuple)) else int(heads)
    head_dim = int(get("attention.key_length"))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    vocab = int(meta.get(p + "vocab_size", emb["dims"][1]))
    eos = int(meta.get("tokenizer.ggml.eos_token_id", 200006))
    cfg = {
        "architectures": ["Inkling2LoopForCausalLM" if passes > 1 else "Inkling2ForCausalLM"],
        "model_type": "inkling2_loop_text" if passes > 1 else "inkling2_text",
        "hidden_size": int(get("embedding_length")),
        "num_hidden_layers": layers,
        "moe_intermediate_size": int(get("expert_feed_forward_length")),
        "num_attention_heads": heads, "swa_num_attention_heads": heads,
        "num_key_value_heads": kv_global, "swa_num_key_value_heads": kv_local,
        "head_dim": head_dim, "swa_head_dim": int(get("attention.key_length_swa", default=head_dim)),
        "sliding_window_size": int(get("attention.sliding_window")),
        "layer_types": ["hybrid_sliding" if local[i] else "hybrid" for i in range(layers)],
        "d_rel": int(get("d_rel", "attention.relative_length")),
        "rel_extent": int(get("rel_extent", "attention.relative_extent")),
        "conv_kernel_size": int(get("shortconv_kernel", "shortconv.l_cache")),
        "n_routed_experts": int(get("expert_count")),
        "num_experts_per_tok": int(get("expert_used_count")),
        "route_scale": float(meta.get(p + "expert_weights_scale", 1.0)),
        "scoring_func": "sigmoid",
        "log_scaling_n_floor": int(get("log_scaling_n_floor", "attention.log_scale_floor", default=0)),
        "log_scaling_alpha": float(get("log_scaling_alpha", "attention.log_scale_alpha", default=0.0)),
        "qk_l2_clip_threshold": float(get("qk_clip_threshold", "attention.qk_clip")),
        "rel_l2_clip_threshold": float(get("rel_clip_threshold", "attention.relative_clip")),
        "n_layers_per_attn_res_block": int(get("attn_res.block_size")),
        "mlp_gate_softcap": float(get("mlp_gate_softcap", "activation.situ_beta")),
        "mlp_up_softcap": float(get("mlp_up_softcap", "activation.situ_linear_beta")),
        "final_logit_softcapping": float(get("final_logit_softcapping")),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-6)),
        "vocab_size": vocab,
        "unpadded_vocab_size": int(get("unpadded_vocab_size", "vocab_size_unpadded", default=vocab)),
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "eos_token_id": eos,
    }
    if passes > 1:
        cfg.update({"loop_layer_index_start": ls, "loop_layer_index_end": le, "loop_num_passes": passes,
                    "loop_gate_rank": int(get("loop.gate_rank"))})
    return cfg, layers


#: inkling2_loop's metadata names that differ from inkling2's (the rest are inkling2's under the
#: inkling2_loop prefix)
INK2_LOOP_KEYS = {"loop.count": "num_loops", "loop.start": "loop.core_start", "loop.end": "loop.core_end"}


def inkling2_loop_config(meta, tensors, overrides=None):
    """Inkling-2-Mini as mainline llama.cpp lays it out (inkling2_loop: unsloth's Mainline_Support
    files, the same tensors as their inkling2 ones byte for byte). Its metadata is inkling2's under
    inkling2_loop.*, with the loop as loop.count/start/end and block_count and the per-layer arrays
    counting the checkpoint's layers, not the passes; st_gguf.h reads its tensors' names (the loop's
    gates loop_{q,k,v,ffn}_ctrl_*, a loop layer's four message queries in blk.N.loop_msg_query)."""
    p = "inkling2_loop."
    if meta.get(p + "loop.varying"):
        sys.exit("GGUF metadata: inkling2_loop.loop.varying is set (weights that change between the loop's passes), "
                 "which Inkling-2-Mini does not have: not supported")
    view = {k: v for k, v in meta.items() if not k.startswith(p)}
    for k, v in meta.items():
        if k.startswith(p):
            view["inkling2." + INK2_LOOP_KEYS.get(k[len(p):], k[len(p):])] = v
    passes = int(view.get("inkling2.num_loops", 1))
    ls, le = int(view.get("inkling2.loop.core_start", 0)), int(view.get("inkling2.loop.core_end", 0))
    if passes > 1 and 0 < ls < le:   # inkling2_config's block_count counts the layers as they run
        view["inkling2.block_count"] = int(view["inkling2.block_count"]) + (passes - 1) * (le - ls)
        missing = [i for i in range(ls, le) if f"blk.{i}.loop_msg_query.weight" not in tensors]
        if missing:
            sys.exit(f"GGUF: the loop's layer {missing[0]} has no loop_msg_query.weight")
    return inkling2_config(view, tensors, overrides)


def glm5next_config(meta, tensors, overrides=None):
    """GLM-5.3-Flash (llama.cpp's glm5-next) as the glm53 engine's config.json, the shape of
    zai-org's (Glm5NextForConditionalGeneration, its text_config). head_count_kv marks the MLA
    layers (1) among the KDA ones (0); the MTP block counts in block_count only where the file
    holds it."""
    p = "glm5-next."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    blocks = int(need("block_count"))
    nextn = int(meta.get(p + "nextn_predict_layers", 0))
    has_mtp = nextn > 0 and f"blk.{blocks - 1}.nextn.eh_proj.weight" in tensors
    layers = blocks - nextn if has_mtp else blocks
    kv = need("attention.head_count_kv")
    kinds = ["deepseek_sparse_attention" if int(x) else "linear_attention" for x in kv][:layers]
    dense = int(meta.get(p + "leading_dense_block_count", 0))
    heads = int(need("attention.head_count"))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    itypes = meta.get(p + "attention.indexer.types")
    clamp = meta.get(p + "swiglu_clamp_exp") or [10.0]
    text = {
        "model_type": "glm5_next_text",
        "vocab_size": int(meta.get(p + "vocab_size", emb["dims"][1])),
        "hidden_size": int(need("embedding_length")),
        "intermediate_size": int(need("feed_forward_length")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": heads,
        "n_shared_experts": int(meta.get(p + "expert_shared_count", 1)), "n_routed_experts": int(need("expert_count")),
        "num_experts_per_tok": int(need("expert_used_count")),
        "kv_lora_rank": int(need("attention.kv_lora_rank")), "q_lora_rank": int(need("attention.q_lora_rank")),
        "qk_rope_head_dim": int(meta.get(p + "rope.dimension_count", 0)),
        "qk_nope_head_dim": int(need("attention.key_length_mla")), "v_head_dim": int(need("attention.value_length_mla")),
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "layer_types": kinds,
        "mlp_layer_types": ["dense"] * dense + ["sparse"] * (layers - dense), "first_k_dense_replace": dense,
        "index_topk": int(need("attention.indexer.top_k")), "index_kpool": int(meta.get(p + "attention.indexer.kpool", 1)),
        "index_head_dim": int(need("attention.indexer.key_length")), "index_n_heads": int(need("attention.indexer.head_count")),
        "index_kpool_always_select_tail": bool(meta.get(p + "attention.indexer.kpool_select_tail", True)),
        "linear_head_dim": int(need("kda.head_dim")), "linear_num_heads": heads,
        "linear_conv_kernel_dim": int(need("ssm.conv_kernel")),
        "linear_attn_config": {"num_heads": heads, "head_dim": int(need("kda.head_dim")),
                               "short_conv_kernel_size": int(need("ssm.conv_kernel")),
                               "gate_lower_bound": float(meta.get(p + "kda.gate_lower_bound", -5.0)),
                               "kda_layers": [i for i in range(layers) if kinds[i] == "linear_attention"]},
        "hc_mult": int(need("hyper_connection.count")), "hc_sinkhorn_iters": int(need("hyper_connection.sinkhorn_iterations")),
        "hc_eps": float(meta.get(p + "hyper_connection.epsilon", 1e-6)),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5)),
        "routed_scaling_factor": float(meta.get(p + "expert_weights_scale", 1.0)),
        "norm_topk_prob": bool(meta.get(p + "expert_weights_norm", True)),
        "swiglu_limit": float(clamp[0]),
        "num_nextn_predict_layers": nextn if has_mtp else 0,
        "mla_use_nope": True, "scoring_func": "sigmoid", "tie_word_embeddings": False,
        "bos_token_id": meta.get("tokenizer.ggml.bos_token_id"), "eos_token_id": meta.get("tokenizer.ggml.eos_token_id"),
    }
    if itypes is not None:
        text["indexer_types"] = ["full" if t else "shared" for t in itypes][:layers]
    return {"architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next", "text_config": text}, layers


def glmdsa_shared(tensors, readers, layers):
    """Each layer's indexer as the model has it: its own ("full") where its weights are in the
    file and not the layer before's byte for byte. unsloth's GLM-5.3 files hold a shared layer's
    weights as a copy of the full layer's it reuses (zai-org's config: indexer_types, the full
    layers every index_topk_freq), and such a layer reuses that layer's selection ("shared")."""
    full = [f"blk.{i}.indexer.attn_q_b.weight" in tensors for i in range(layers)]
    if not readers:
        return full

    def blob(i):
        out = []
        for k in ("attn_k.weight", "proj.weight", "k_norm.weight"):
            t = tensors.get(f"blk.{i}.indexer.{k}")
            if t is None:
                return None
            out.append(readers[t["part"]].read_tensor(t))
        return out
    prev = blob(0) if full[0] else None
    for i in range(1, layers):
        cur = blob(i) if full[i] else None
        if cur is not None and cur == prev:
            full[i] = False
        prev = cur
    return full


def glmdsa_config(meta, tensors, overrides=None):
    """GLM-5.2 / GLM-5.3 (llama.cpp's glm-dsa) as the colibri engine's config.json, the shape
    of zai-org's (GlmMoeDsaForCausalLM). The NextN block counts in block_count only where the
    file holds it; a layer whose indexer weights are in the file, and not a copy of the layer
    before's (overrides["readers"] reads them: glmdsa_shared), indexes on its own ("full"), one
    without reuses the previous selection ("shared")."""
    p = "glm-dsa."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    blocks = int(need("block_count"))
    nextn = int(meta.get(p + "nextn_predict_layers", 0))
    has_mtp = nextn > 0 and f"blk.{blocks - 1}.nextn.eh_proj.weight" in tensors
    layers = blocks - nextn if has_mtp else blocks
    heads = int(need("attention.head_count"))
    rope = int(need("rope.dimension_count"))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    if int(meta.get(p + "expert_group_count", 1)) != 1:
        sys.exit("glm-dsa: expert groups other than 1 are not this model")
    cfg = {
        "architectures": ["GlmMoeDsaForCausalLM"], "model_type": "glm_moe_dsa",
        "vocab_size": int(meta.get(p + "vocab_size", emb["dims"][1])),
        "hidden_size": int(need("embedding_length")),
        "intermediate_size": int(need("feed_forward_length")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": heads,
        "n_routed_experts": int(need("expert_count")), "num_experts_per_tok": int(need("expert_used_count")),
        "n_shared_experts": int(meta.get(p + "expert_shared_count", 1)),
        "first_k_dense_replace": int(meta.get(p + "leading_dense_block_count", 0)),
        "q_lora_rank": int(need("attention.q_lora_rank")), "kv_lora_rank": int(need("attention.kv_lora_rank")),
        "qk_rope_head_dim": rope, "qk_nope_head_dim": int(need("attention.key_length_mla")) - rope,
        "v_head_dim": int(need("attention.value_length_mla")),
        "n_group": 1, "topk_group": 1, "topk_method": "noaux_tc", "scoring_func": "sigmoid",
        "norm_topk_prob": bool(meta.get(p + "expert_weights_norm", True)),
        "routed_scaling_factor": float(meta.get(p + "expert_weights_scale", 1.0)),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5)),
        "rope_parameters": {"rope_type": "default", "rope_theta": float(meta.get(p + "rope.freq_base", 10000.0))},
        "max_position_embeddings": int(meta.get(p + "context_length", 202752)),
        "index_topk": int(need("attention.indexer.top_k")), "index_n_heads": int(need("attention.indexer.head_count")),
        "index_head_dim": int(need("attention.indexer.key_length")),
        "indexer_types": ["full" if f else "shared" for f in glmdsa_shared(tensors, (overrides or {}).get("readers"), layers)],
        "num_nextn_predict_layers": nextn if has_mtp else 0,
        "tie_word_embeddings": "output.weight" not in tensors,
        "bos_token_id": meta.get("tokenizer.ggml.bos_token_id"), "eos_token_id": meta.get("tokenizer.ggml.eos_token_id"),
    }
    return cfg, layers


def mistral_large4_config(meta, tensors, overrides=None):
    """Mistral-Large-4 (mistral-large4) as the colibri engine's config.json, the shape of
    Mistral's (MistralLarge4ForConditionalGeneration's text_config): GLM-5.2's DSA attention
    without the query LoRA, the layers' rotary pattern, KV sources and indexer types by layer,
    YaRN, a softmax router, the final logit softcap."""
    p = "mistral-large4."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    rope = int(need("rope.dimension_count"))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    if int(meta.get(p + "expert_group_count", 1)) != 1:
        sys.exit("mistral-large4: expert groups other than 1 are not this model")
    if int(meta.get(p + "expert_gating_func", 1)) != 1:
        sys.exit("mistral-large4: a router other than softmax (expert_gating_func 1) is not this model")
    flags = lambda k: [bool(x) for x in need(k)][:layers]
    rope_on, full = flags("attention.rope_pattern"), flags("attention.indexer.types")
    source = [int(x) for x in need("attention.kv_source_map")][:layers]
    cfg = {
        "architectures": ["MistralLarge4ForCausalLM"], "model_type": "mistral_large4",
        "vocab_size": int(meta.get(p + "vocab_size", emb["dims"][1])),
        "hidden_size": int(need("embedding_length")),
        "intermediate_size": int(need("feed_forward_length")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "num_hidden_layers": layers, "num_attention_heads": int(need("attention.head_count")),
        "num_key_value_heads": int(need("attention.head_count")),
        "n_routed_experts": int(need("expert_count")), "num_experts_per_tok": int(need("expert_used_count")),
        "n_shared_experts": int(meta.get(p + "expert_shared_count", 1)),
        "first_k_dense_replace": int(meta.get(p + "leading_dense_block_count", 0)),
        "q_lora_rank": 0, "kv_lora_rank": int(need("attention.kv_lora_rank")),
        "qk_rope_head_dim": rope, "qk_nope_head_dim": int(need("attention.key_length_mla")) - rope,
        "v_head_dim": int(need("attention.value_length_mla")),
        "n_group": 1, "topk_group": 1, "scoring_func": "softmax", "norm_topk_prob": True,
        "routed_scaling_factor": float(meta.get(p + "expert_weights_scale", 1.0)),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5)),
        "indexer_norm_eps": float(meta.get(p + "attention.layer_norm_epsilon", 1e-6)),
        "rope_parameters": {
            "rope_type": str(meta.get(p + "rope.scaling.type", "default")),
            "rope_theta": float(meta.get(p + "rope.freq_base", 10000.0)),
            "factor": float(meta.get(p + "rope.scaling.factor", 1.0)),
            "original_max_position_embeddings": int(meta.get(p + "rope.scaling.original_context_length", 0)),
            "beta_fast": float(meta.get(p + "rope.scaling.yarn_beta_fast", 32.0)),
            "beta_slow": float(meta.get(p + "rope.scaling.yarn_beta_slow", 1.0)),
            "attention_factor": 1.0},
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "index_topk": int(need("attention.indexer.top_k")), "index_n_heads": int(need("attention.indexer.head_count")),
        "index_head_dim": int(need("attention.indexer.key_length")),
        "indexer_types": ["full" if f else "shared" for f in full],
        "no_rope_layers": [1 if r else 0 for r in rope_on],
        "kv_source_layers": source,
        "final_logit_softcapping": float(meta.get(p + "final_logit_softcapping", 0.0)),
        "tie_word_embeddings": "output.weight" not in tensors,
        "bos_token_id": meta.get("tokenizer.ggml.bos_token_id"), "eos_token_id": meta.get("tokenizer.ggml.eos_token_id"),
    }
    return cfg, layers


def nemochonk_config(meta, tensors, overrides=None):
    """Mistral's NemoChonk (Mistral 5 Nano) as the nemochonk engine reads it: config.json for the planner
    (the snapshot's keys) and params.json in Mistral's shape (nemochonk_params). The layer pattern from the
    blocks: a GDP mixer where the block has no KV head, attention where it has one; a dense FFN where
    feed_forward_length is set, a MoE where expert_feed_forward_length is, none where neither is."""
    p = "nemochonk."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    per = lambda k: [int(x) for x in need(k)][:layers] if isinstance(need(k), (list, tuple)) else [int(need(k))] * layers
    kv, ff, eff = per("attention.head_count_kv"), per("feed_forward_length"), per("expert_feed_forward_length")
    pattern = "".join(("*" if kv[i] else "M") + ("E" if eff[i] else "-" if ff[i] else "") for i in range(layers))
    heads, dk = int(need("ssm.time_step_rank")), int(need("ssm.state_size"))
    inner = int(need("ssm.inner_size"))
    k0 = tensors.get("blk.0.attn_k.weight") or next((v for n, v in tensors.items() if n.endswith(".attn_k.weight") and not kv[int(n.split(".")[1])]), None)
    hh = k0["dims"][1] // (heads * dk) if k0 else 3
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    vocab = int(meta.get(p + "vocab_size", emb["dims"][1]))
    params = {
        "dim": int(need("embedding_length")), "n_layers": len(pattern), "head_dim": int(need("attention.key_length")),
        "hidden_dim": max(ff), "n_heads": int(need("attention.head_count")), "n_kv_heads": max(kv),
        "rope_theta": float(meta.get(p + "rope.freq_base", 10000.0)),
        "norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5)), "vocab_size": vocab,
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "dsa": {"topk": int(need("attention.indexer.top_k")), "n_heads": int(need("attention.indexer.head_count")),
                "head_dim": int(need("attention.indexer.key_length")),
                "norm_eps": float(meta.get(p + "attention.layer_norm_epsilon", 1e-6))},
        "moe": {"num_experts": int(need("expert_count")), "num_experts_per_tok": int(need("expert_used_count")),
                "routed_scale": float(need("expert_weights_scale")), "expert_hidden_dim": max(eff),
                "num_shared_experts": int(meta.get(p + "expert_shared_count", 1)),
                "expert_latent_dim": int(need("moe_latent_size")),
                "router_bias_space": str(meta.get(p + "router_bias_space", "score"))},
        "gdp": {"n_qk_heads": heads, "n_v_heads": heads, "qk_head_dim": dk, "v_head_dim": inner // heads,
                "conv_kernel_size": int(meta.get(p + "ssm.conv_kernel", 4)), "num_householder": hh},
        # the GGUF has the retention computed (hc_*_mix's diagonal): max_forget only shapes the snapshot's logits
        "residual": {"wide_residual": {"num_residuals": int(need("hyper_connection.count")),
                                       "retention": {"max_forget": 0.1}}},
        "squared_relu_tanh_clamp_scale": 16.0,   # Mistral's ClampedReLU2 (the GGUF does not carry it)
        "hybrid_layer_pattern": pattern,
    }
    cfg = {
        "architectures": ["NemoChonkForCausalLM"], "model_type": "nemochonk",
        "hidden_size": params["dim"], "num_hidden_layers": layers,
        "num_attention_layers": sum(1 for x in kv if x), "num_moe_layers": sum(1 for x in eff if x),
        "num_attention_heads": params["n_heads"], "num_key_value_heads": max(kv), "head_dim": params["head_dim"],
        "vocab_size": vocab, "max_position_embeddings": params["max_position_embeddings"],
        "n_routed_experts": params["moe"]["num_experts"], "num_experts_per_tok": params["moe"]["num_experts_per_tok"],
        "moe_intermediate_size": max(eff), "moe_latent_size": params["moe"]["expert_latent_dim"],
        "index_head_dim": params["dsa"]["head_dim"], "index_topk": params["dsa"]["topk"],
        "linear_num_heads": heads, "linear_key_head_dim": dk, "linear_value_head_dim": inner // heads,
        "num_nextn_predict_layers": 0,
        "bos_token_id": meta.get("tokenizer.ggml.bos_token_id"), "eos_token_id": meta.get("tokenizer.ggml.eos_token_id"),
        "nemochonk_params": params,
    }
    return cfg, layers


def ergo_config(meta, tensors, overrides=None):
    """Amazon Ergo as the ergo engine's config.json, the release's shape, from llama.cpp's GGUFs and
    from antirez's DwarfStar one (antirez/ergo-gguf): the layer kinds from llama.cpp's sliding-window
    pattern (true = sliding, false = global, no RoPE) or from DwarfStar's global period (every
    period-th layer global); the residual gates folded in llama.cpp's (attn_resid_scale), as
    released in DwarfStar's (attn_residual)."""
    p = "ergo."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    if p + "attention.sliding_window_pattern" in meta:
        pattern = [bool(x) for x in meta[p + "attention.sliding_window_pattern"]][:layers]
    elif p + "attention.global_period" in meta:
        period = int(meta[p + "attention.global_period"])
        pattern = [(i + 1) % period != 0 for i in range(layers)] if period > 0 else []
    else:
        sys.exit("GGUF metadata lacks ergo.attention.sliding_window_pattern or ergo.attention.global_period")
    if len(pattern) != layers:
        sys.exit("ergo: the sliding-window pattern does not list every layer")
    folded = "blk.0.attn_resid_scale.weight" in tensors
    if not folded and "blk.0.attn_residual.weight" not in tensors:
        sys.exit("ergo: neither llama.cpp's residual scales (attn_resid_scale) nor the released gates (attn_residual)")
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    hidden, heads = int(need("embedding_length")), int(need("attention.head_count"))
    if int(need("attention.key_length")) * heads != hidden:
        sys.exit("ergo: the head dim is not hidden_size / heads")
    cfg = {
        "architectures": ["ErgoForCausalLM"], "model_type": "ergo",
        "vocab_size": int(emb["dims"][1]), "hidden_size": hidden, "head_dim": hidden // heads,
        "num_hidden_layers": layers, "num_attention_heads": heads,
        "num_key_value_heads": int(need("attention.head_count_kv")),
        "num_dense_blocks": int(meta.get(p + "leading_dense_block_count", 1)),
        "first_dense_intermediate_size": int(need("feed_forward_length")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "intermediate_size": int(need("expert_feed_forward_length")),
        "shared_intermediate_size": int(need("expert_shared_feed_forward_length")),
        "num_experts": int(need("expert_count")), "num_experts_per_tok": int(need("expert_used_count")),
        "moe_routed_scaling_factor": float(need("expert_weights_scale")),
        "rms_norm_eps": float(need("attention.layer_norm_rms_epsilon")),
        "rope_theta": float(need("rope.freq_base")),
        "local_attention_window": int(need("attention.sliding_window")),
        "layer_types": ["sliding_attention" if pattern[i] else "full_attention" for i in range(layers)],
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "tie_word_embeddings": "output.weight" not in tensors,
        "bos_token_id": meta.get("tokenizer.ggml.bos_token_id"), "eos_token_id": meta.get("tokenizer.ggml.eos_token_id"),
    }
    if folded:
        # llama.cpp's converter folds each residual gate: the norm after a branch times sig(w), and
        # the residual's scale sqrt(1 + sig(w)) * exp(-softplus(w) / 2) as the tensor (checked on
        # the IQ2_XXS GGUF against the release: within 4e-7)
        cfg["residual_gates"] = "folded"
    if p + "expert_preload_order" in meta:
        # DwarfStar's calibrated hot experts, layer * experts + expert, hottest first: the engine's
        # warm start when no history of its own is there yet
        cfg["expert_preload_order"] = [int(x) for x in meta[p + "expert_preload_order"]]
    return cfg, layers


def mimo2_config(meta, tensors, overrides=None):
    """MiMo-V2 (llama.cpp's mimo2) as the mimo engine's config.json, the shape of Xiaomi's
    (MiMoV2FlashForCausalLM): the layer kinds from the sliding-window pattern, the MoE layers
    from the files' expert tensors, each kind's KV heads and attention sinks from its layers.
    The converter writes qkv_proj as one [Q|K|V] (qkv_shards 1); the NextN blocks past the
    model's layers are not this engine's."""
    p = "mimo2."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count")) - int(meta.get(p + "nextn_predict_layers", 0))
    pattern = [int(x) for x in need("attention.sliding_window_pattern")][:layers]
    kv = need("attention.head_count_kv")
    kv = [int(x) for x in kv] if isinstance(kv, list) else [int(kv)] * layers
    moe = [int(f"blk.{i}.ffn_gate_exps.weight" in tensors) for i in range(layers)]
    head_dim, rope = int(need("attention.key_length")), int(need("rope.dimension_count"))
    kinds = {k: [i for i in range(layers) if pattern[i] == k] for k in (0, 1)}
    if not kinds[0] or not kinds[1]:
        sys.exit("mimo2: the GGUF has no full-attention or no sliding-window layer")
    kv_of = {k: {kv[i] for i in kinds[k]} for k in (0, 1)}
    if len(kv_of[0]) != 1 or len(kv_of[1]) != 1:
        sys.exit("mimo2: a layer kind with two KV head counts")
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    sink = {k: f"blk.{kinds[k][0]}.attn_sinks.weight" in tensors for k in (0, 1)}
    heads = int(need("attention.head_count"))
    cfg = {
        "architectures": ["MiMoV2FlashForCausalLM"], "model_type": "mimo_v2",
        "vocab_size": int(meta.get(p + "vocab_size", emb["dims"][1])),
        "hidden_size": int(need("embedding_length")), "intermediate_size": int(need("feed_forward_length")),
        "num_hidden_layers": layers, "hybrid_layer_pattern": pattern, "moe_layer_freq": moe,
        "num_attention_heads": heads, "num_key_value_heads": kv_of[0].pop(),
        "head_dim": head_dim, "v_head_dim": int(need("attention.value_length")),
        "swa_num_attention_heads": heads, "swa_num_key_value_heads": kv_of[1].pop(),
        "swa_head_dim": head_dim, "swa_v_head_dim": int(need("attention.value_length")),
        "sliding_window": int(need("attention.sliding_window")),
        "add_full_attention_sink_bias": sink[0], "add_swa_attention_sink_bias": sink[1],
        "attention_value_scale": float(meta.get(p + "attention.value_scale", 1.0)),
        # int(head_dim * factor) is the rotary width the engine takes
        "partial_rotary_factor": (rope + 0.5) / head_dim,
        "rope_theta": float(meta.get(p + "rope.freq_base", 10000.0)),
        "swa_rope_theta": float(meta.get(p + "rope.freq_base_swa", meta.get(p + "rope.freq_base", 10000.0))),
        "n_routed_experts": int(need("expert_count")), "num_experts_per_tok": int(need("expert_used_count")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "n_group": 1, "topk_group": 1, "topk_method": "noaux_tc", "scoring_func": "sigmoid",
        "norm_topk_prob": bool(meta.get(p + "expert_weights_norm", True)),
        "routed_scaling_factor": float(meta.get(p + "expert_weights_scale", 1.0)),
        "layernorm_epsilon": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-6)),
        "max_position_embeddings": int(meta.get(p + "context_length", 262144)),
        "qkv_shards": 1, "tie_word_embeddings": "output.weight" not in tensors,
        "bos_token_id": meta.get("tokenizer.ggml.bos_token_id"), "eos_token_id": meta.get("tokenizer.ggml.eos_token_id"),
    }
    return cfg, layers


def deepseek41_meta_config(meta, tensors):
    """The published deepseek41 GGUFs (K-quant and IQ types) carry no config.json:
    the checkpoint's text_config from its keys (conversion writes each from one of them).
    No DSpark head and no vision tower in these files: their own GGUFs hold them (the
    DSpark head's keys come from dspark_head, when main finds one)."""
    p = "deepseek41."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    gating = int(meta.get(p + "expert_gating_func", 4))
    if gating != 4:
        sys.exit(f"{p}expert_gating_func {gating}: the engine routes with sqrt(softplus) (4) only")
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    clamp = meta.get(p + "swiglu_clamp_exp") or [10.0]
    text = {
        "model_type": "deepseek_v41_text",
        "vocab_size": int(emb["dims"][1]),
        "hidden_size": int(need("embedding_length")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "num_hidden_layers": int(need("block_count")),
        "num_attention_heads": int(need("attention.head_count")),
        "num_key_value_heads": int(meta.get(p + "attention.head_count_kv", 1)),
        "head_dim": int(need("attention.key_length")),
        "qk_rope_head_dim": int(need("rope.dimension_count")),
        "q_lora_rank": int(need("attention.q_lora_rank")),
        "o_lora_rank": int(need("attention.output_lora_rank")),
        "o_groups": int(need("attention.output_group_count")),
        "hidden_act": "silu",
        "swiglu_limit": float(clamp[0]),
        "rms_norm_eps": float(need("attention.layer_norm_rms_epsilon")),
        "tie_word_embeddings": "output.weight" not in tensors,
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "rope_theta": float(meta.get(p + "rope.freq_base", 10000.0)),
        "rope_scaling": {
            "rope_type": meta.get(p + "rope.scaling.type", "yarn"),
            "factor": float(meta.get(p + "rope.scaling.factor", 1.0)),
            "beta_fast": int(meta.get(p + "rope.scaling.yarn_beta_fast", 32)),
            "beta_slow": int(meta.get(p + "rope.scaling.yarn_beta_slow", 1)),
            "original_max_position_embeddings": int(meta.get(p + "rope.scaling.original_context_length",
                                                             meta.get(p + "context_length", 65536))),
        },
        "n_routed_experts": int(need("expert_count")),
        "n_shared_experts": int(meta.get(p + "expert_shared_count", 1)),
        "num_experts_per_tok": int(need("expert_used_count")),
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "norm_topk_prob": bool(meta.get(p + "expert_weights_norm", True)),
        "routed_scaling_factor": float(meta.get(p + "expert_weights_scale", 1.0)),
        "sliding_window": int(need("attention.sliding_window")),
        "compress_ratios": [int(r) for r in need("attention.compress_ratios")],
        "compress_rope_theta": float(need("attention.compress_rope_freq_base")),
        "kv_source_layer_ids": [int(x) for x in need("attention.kv_source_layers")],
        "index_source_layer_ids": [int(x) for x in need("attention.indexer.source_layers")],
        "index_n_heads": int(need("attention.indexer.head_count")),
        "index_head_dim": int(need("attention.indexer.key_length")),
        "index_topk": int(need("attention.indexer.top_k")),
        "candidate_source_layer_id": int(need("attention.indexer.candidate_source_layer")),
        "candidate_topk_blocks": int(need("attention.indexer.candidate_top_k_blocks")),
        "candidate_block_size": int(need("attention.indexer.candidate_block_size")),
        "hc_mult": int(need("hyper_connection.count")),
        "hc_sinkhorn_iters": int(need("hyper_connection.sinkhorn_iterations")),
        "hc_eps": float(meta.get(p + "hyper_connection.epsilon", 1e-6)),
        "num_nextn_predict_layers": 0,
    }
    if p + "ple.layers" in meta:   # the engram: dsv41_engram.json carries its tables (deepseek41_engram)
        text.update({"engram_layer_ids": [int(x) for x in need("ple.layers")],
                     "engram_max_ngram_size": int(need("ple.ngram_size")),
                     "engram_n_heads": int(need("ple.heads_per_ngram")),
                     "engram_head_dim": int(need("embedding_length_per_layer_input")),
                     "engram_pad_token_id": int(meta.get(p + "engram.pad_token_id", 2)),
                     "engram_vocab_size": int(meta.get(p + "engram.vocab_size", 0)),
                     "engram_compressed_vocab_size": int(meta.get(p + "engram.compressed_vocab_size", 0))})
    return {"architectures": ["DeepseekV41ForConditionalGeneration"], "model_type": "deepseek_v41",
            "bos_token_id": int(meta.get("tokenizer.ggml.bos_token_id", 0)),
            "eos_token_id": int(meta.get("tokenizer.ggml.eos_token_id", 1)), "text_config": text}


def deepseek41_config(meta, tensors, overrides=None):
    """DeepSeek V4.1: a deepseek41 file may carry the checkpoint's config.json whole
    (deepseek41.config), and the engine reads it as it is; the published K-quant and IQ files have its keys
    (deepseek41_meta_config). The model's layers are the blocks with attention (no MTP
    block in these files)."""
    raw = meta.get("deepseek41.config")
    cfg = json.loads(raw) if raw else deepseek41_meta_config(meta, tensors)
    text = cfg.get("text_config", cfg)
    layers = int(text["num_hidden_layers"])
    present = sum(1 for b in range(layers + 8) if f"blk.{b}.attn_q_a.weight" in tensors)
    if present != layers:
        sys.exit(f"deepseek41: {present} blocks with attention, the config declares {layers}")
    return cfg, layers


def deepseek41_engram(meta, cfg):
    """dsv41_engram.json, the sidecar the engine reads (tools/prepare_dsv41.py writes the same
    from the checkpoint and its tokenizer), from the GGUF's engram metadata: the primes of
    every (n-gram, head) bucket, their offsets, the hash multipliers (as decimal strings:
    past the 53 bits a double keeps) and the compressed token map. None without engram."""
    t = cfg.get("text_config", cfg)
    ids = list(t.get("engram_layer_ids") or [])
    if not ids:
        return None
    if "deepseek41.engram.primes" not in meta and "deepseek41.ple.layers" in meta:
        return deepseek41_ple_engram(meta, t, ids)
    p = "deepseek41.engram."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    if list(need("layer_ids")) != ids:
        sys.exit("deepseek41: the engram layers of the metadata and of the config differ")
    if need("encoding") != "e4m3_e8m0_32_row264":
        sys.exit(f"deepseek41: engram encoding {need('encoding')!r} is not one the engine reads")
    n, heads = int(t["engram_max_ngram_size"]), int(t["engram_n_heads"])
    primes_flat, mult_flat = [int(x) for x in need("primes")], [int(x) for x in need("multipliers")]
    per = (n - 1) * heads
    if len(primes_flat) != len(ids) * per or len(mult_flat) != len(ids) * n:
        sys.exit("deepseek41: engram primes / multipliers are not one set per table")
    primes, offsets = [], []
    for i in range(len(ids)):
        flat = primes_flat[i * per:(i + 1) * per]
        if sum(flat) != int(need("rows")[i]):
            sys.exit(f"deepseek41: engram table {i}: primes sum to {sum(flat)} rows, the file has {need('rows')[i]}")
        primes.append([flat[k * heads:(k + 1) * heads] for k in range(n - 1)])
        acc, off = 0, []
        for v in flat:
            off.append(acc); acc += v
        offsets.append(off)
    token_map = [int(x) for x in need("token_map")]
    return {"max_ngram_size": n, "n_heads": heads, "head_dim": int(t["engram_head_dim"]),
            "pad_id": token_map[int(t.get("engram_pad_token_id", 2))], "layer_ids": ids,
            "num_embeddings": [int(x) for x in need("rows")], "primes": primes, "offsets": offsets,
            "multipliers": [[str(v) for v in mult_flat[i * n:(i + 1) * n]] for i in range(len(ids))],
            "token_map": token_map}


def deepseek41_ple_engram(meta, t, ids):
    """The sidecar from the published deepseek41 GGUFs' keys: every table in one tensor
    (per_layer_token_embd, the engine's engram.embed.weight) whose head_offsets run over all
    of them, so a table's offsets are the file's and each layer reads the whole tensor."""
    p = "deepseek41."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    n, heads = int(t["engram_max_ngram_size"]), int(t["engram_n_heads"])
    per = (n - 1) * heads
    sizes, offs = [int(x) for x in need("ple.head_vocab_sizes")], [int(x) for x in need("ple.head_offsets")]
    mult = [int(x) for x in need("ple.layer_multipliers")]
    if len(sizes) != len(ids) * per or len(offs) != len(sizes) or len(mult) != len(ids) * n:
        sys.exit("deepseek41: the engram's head sizes, offsets and multipliers are not one set per table")
    acc = 0
    for k, (sz, off) in enumerate(zip(sizes, offs)):
        if off != acc:
            sys.exit(f"deepseek41: engram head {k} starts at row {off}, the heads before it end at {acc}")
        acc += sz
    token_map = [int(x) for x in need("engram.token_map")]
    return {"max_ngram_size": n, "n_heads": heads, "head_dim": int(t["engram_head_dim"]),
            "pad_id": token_map[int(t.get("engram_pad_token_id", 2))], "layer_ids": ids,
            "num_embeddings": [sum(sizes[i * per:(i + 1) * per]) for i in range(len(ids))],
            "primes": [[sizes[i * per + k * heads:i * per + (k + 1) * heads] for k in range(n - 1)] for i in range(len(ids))],
            "offsets": [offs[i * per:(i + 1) * per] for i in range(len(ids))],
            "multipliers": [[str(v) for v in mult[i * n:(i + 1) * n]] for i in range(len(ids))],
            "token_map": token_map}


def kimik3_config(meta, tensors, overrides=None):
    """kimi-k3 (Kimi K3): the checkpoint's text_config (kimi_linear) from the keys, as
    kimi_k3.c and the planner read it. The KDA layers are those whose head_count_kv is 0,
    the MLA layers' 1; MLA's own head sizes are key_length_mla and value_length_mla (the
    plain key_length and value_length are the KDA side's). The routed experts work in the
    latent (expert_latent_length) between ffn_routed_up and ffn_routed_down."""
    p = "kimi-k3."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    kv = [int(x) for x in need("attention.head_count_kv")]
    if len(kv) != layers or any(v not in (0, 1) for v in kv):
        sys.exit(f"{p}attention.head_count_kv: not one 0 (KDA) or 1 (MLA) a layer")
    gating = int(meta.get(p + "expert_gating_func", 2))
    if gating != 2:
        sys.exit(f"{p}expert_gating_func {gating}: the engine routes with sigmoid scores (2) only")
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    rope, qk = int(need("rope.dimension_count")), int(need("attention.key_length_mla"))
    heads = int(need("attention.head_count"))
    text = {
        "model_type": "kimi_linear",
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "vocab_size": int(emb["dims"][1]),
        "first_k_dense_replace": int(need("leading_dense_block_count")),
        "intermediate_size": int(need("feed_forward_length")),
        "num_attention_heads": heads,
        "q_lora_rank": int(need("attention.q_lora_rank")),
        "kv_lora_rank": int(need("attention.kv_lora_rank")),
        "qk_nope_head_dim": qk - rope,
        "qk_rope_head_dim": rope,
        "v_head_dim": int(need("attention.value_length_mla")),
        "num_experts": int(need("expert_count")),
        "num_experts_per_token": int(need("expert_used_count")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "routed_expert_hidden_size": int(need("expert_latent_length")),
        "num_shared_experts": int(need("expert_shared_count")),
        "attn_res_block_size": int(need("attn_res.block_size")),
        "activation_situ_beta": float(need("activation.situ_beta")),
        "activation_situ_linear_beta": float(need("activation.situ_linear_beta")),
        "rms_norm_eps": float(need("attention.layer_norm_rms_epsilon")),
        "rope_parameters": {"rope_theta": float(meta.get(p + "rope.freq_base", 10000.0))},
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "routed_scaling_factor": float(meta.get(p + "expert_weights_scale", 1.0)),
        "norm_topk_prob": bool(meta.get(p + "expert_weights_norm", True)),
        "linear_attn_config": {"num_heads": heads, "head_dim": int(need("kda.head_dim")),
                               "short_conv_kernel_size": int(need("ssm.conv_kernel")),
                               "gate_lower_bound": float(meta.get(p + "kda.gate_lower_bound", -5.0)),
                               "kda_layers": [i + 1 for i, v in enumerate(kv) if v == 0]},
    }
    present = sum(1 for b in range(layers + 4) if f"blk.{b}.attn_norm.weight" in tensors)
    if present != layers:
        sys.exit(f"kimi-k3: {present} blocks, the config declares {layers}")
    cfg = {"architectures": ["KimiK3ForConditionalGeneration"], "model_type": "kimi_k3",
           "bos_token_id": int(meta.get("tokenizer.ggml.bos_token_id", 163584)),
           "eos_token_id": int(meta.get("tokenizer.ggml.eos_token_id", 163586)), "text_config": text}
    return cfg, layers


def olmoe_config(meta, tensors, overrides=None):
    """OLMoE (llama.cpp's olmoe: OLMoE-1B-7B) as the olmoe engine's config.json. The converter
    keeps q and k in the checkpoint's layout and writes no norm_topk_prob: false, as the
    official checkpoints have it, unless the file says expert_weights_norm."""
    p = "olmoe."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    layers = int(need("block_count"))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    cfg = {
        "model_type": "olmoe", "architectures": ["OlmoeForCausalLM"],
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "num_attention_heads": int(need("attention.head_count")),
        "num_key_value_heads": int(meta.get(p + "attention.head_count_kv", need("attention.head_count"))),
        "num_experts": int(need("expert_count")),
        "num_experts_per_tok": int(need("expert_used_count")),
        "intermediate_size": int(meta.get(p + "expert_feed_forward_length", need("feed_forward_length"))),
        "norm_topk_prob": bool(meta.get(p + "expert_weights_norm", False)),
        "vocab_size": int(emb["dims"][1]),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5)),
        "max_position_embeddings": int(meta.get(p + "context_length", 4096)),
        "rope_theta": float(meta.get(p + "rope.freq_base", 10000.0)),
        "tie_word_embeddings": "output.weight" not in tensors,
        "hidden_act": "silu",
        "bos_token_id": meta.get("tokenizer.ggml.bos_token_id"), "eos_token_id": meta.get("tokenizer.ggml.eos_token_id"),
    }
    return cfg, layers


def qwen4exp_config(meta, tensors, overrides=None):
    """Qwen3.8-Flash-Next / Qwen4-35B-A3B (llama.cpp's qwen4exp / qwen4moe) as the qwen38
    engine's config.json. The PLE table is one tensor here (per_layer_token_embd), so
    split_ngram_parts is 1; its hash constants stay in the GGUF metadata, where the engine
    reads them."""
    p = "qwen4moe." if "qwen4moe.block_count" in meta else "qwen4exp."
    overrides = overrides or {}
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0))
    layers = int(need("block_count")) - n_mtp
    head_dim = int(need("attention.key_length"))
    rope_n = int(meta.get(p + "rope.dimension_count", head_dim))
    vh, kh = int(need("ssm.time_step_rank")), int(need("ssm.group_count"))
    inner = int(need("ssm.inner_size"))
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    ratios = [int(r) for r in meta.get(p + "attention.compress_ratios", [])][:layers]
    if p + "attention.recurrent_layers" in meta:
        recurrent = [int(r) for r in meta[p + "attention.recurrent_layers"]][:layers]
    else:   # files from before llama.cpp wrote recurrent_layers (unsloth's): every Nth layer attends
        every = int(need("full_attention_interval"))
        recurrent = [int((i + 1) % every != 0) for i in range(layers)]
    if any(ratios) and [int(not r) for r in ratios] != recurrent:
        sys.exit("GGUF metadata disagrees on the attention layers: compress_ratios vs the recurrent layers")
    ratio = int(overrides.get("indexer_compress_ratio") or max(ratios or [0]))
    if not ratio:
        sys.exit("GGUF metadata gives no indexer compress ratio (attention.compress_ratios is all 0): "
                 "pass --indexer-compress-ratio")
    attn = [i for i in range(layers) if not recurrent[i]]
    idx_dim = int(need("attention.indexer.key_length"))
    kproj = tensors.get(f"blk.{attn[0]}.indexer.k_proj.weight") if attn else None
    if kproj is None:
        sys.exit("GGUF has no indexer k_proj")
    ple_layers = list(meta.get(p + "ple.layers", []))
    ngram, per = int(need("ple.ngram_size")), int(need("ple.heads_per_ngram"))
    row = int(need("embedding_length_per_layer_input"))
    theta = float(meta.get(p + "rope.freq_base", 10000000.0))
    is_qwen4_moe = (
        p == "qwen4moe."
        or "Qwen4 Jinja chat template" in str(meta.get("tokenizer.chat_template") or "")
        or str(meta.get("general.basename") or "").lower() == "qwen4"
        or str(meta.get("general.name") or "").lower().startswith("qwen4")
    )
    cfg = {
        "model_type": "qwen4_moe_text" if is_qwen4_moe else "qwen4_exp_text",
        "architectures": ["Qwen4MoeForCausalLM" if is_qwen4_moe else "Qwen4ExpForCausalLM"],
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "vocab_size": int(emb["dims"][1]),
        "max_position_embeddings": int(meta.get(p + "context_length", 262144)),
        "eos_token_id": int(meta.get(p + "ple.eos_token_id", meta.get("tokenizer.ggml.eos_token_id", -1))),
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-6)),
        "rope_parameters": {"rope_type": "default", "rope_theta": theta, "partial_rotary_factor": rope_n / head_dim},
        "partial_rotary_factor": rope_n / head_dim,
        "hc_count": int(need("hyper_connection.count")),
        "hc_lowrank": int(need("hyper_connection.low_rank")),
        "num_attention_heads": int(need("attention.head_count")),
        "num_key_value_heads": int(need("attention.head_count_kv")),
        "head_dim": head_dim,
        "indexer_n_heads": int(need("attention.indexer.head_count")),
        "indexer_kv_heads": int(kproj["dims"][1]) // idx_dim,
        "indexer_head_dim": idx_dim,
        "indexer_budget": int(need("attention.indexer.top_k")),
        "indexer_compress_ratio": ratio,
        "num_experts": int(need("expert_count")),
        "num_experts_per_tok": int(need("expert_used_count")),
        "moe_intermediate_size": int(need("expert_feed_forward_length")),
        "shared_expert_intermediate_size": int(meta.get(p + "expert_shared_feed_forward_length", need("expert_feed_forward_length"))),
        "norm_topk_prob": True,
        "linear_num_key_heads": kh,
        "linear_num_value_heads": vh,
        "linear_key_head_dim": int(need("ssm.state_size")),
        "linear_value_head_dim": inner // vh,
        "linear_conv_kernel_dim": int(need("ssm.conv_kernel")),
        "layer_types": ["linear_attention" if r else "full_attention" for r in recurrent],
        "ple_layer_ids": [int(i) + 1 for i in ple_layers],
        "ngram_size": ngram,
        "heads_per_ngram": per,
        "ple_conv_kernel_size": int(need("ple.conv_kernel")),
        "ple_embed_dim": row * (ngram - 1) * per,
        "split_ngram_parts": 1,
        "hidden_act": "silu",
        "output_gate_type": "sigmoid",
        "attention_bias": False,
        "tie_word_embeddings": False,
    }
    return cfg, layers


def hy_v4_flash_config(meta, tensors, overrides=None):
    """Tencent Hy4-Flash (hy_v4_flash): iHC + hybrid Gated-MLA/DSA + SWA + Engram + LatentMoE.
    Supports all standard GGUFs, AngelSlim GGUFs (Q4_K_M, Q3_K, IQ2_AH, SPARK-4Bit, SPARK-4Bit-Fast),
    pruned-expert builds (Prune25), and builds with optional MTP/NextN blocks (MTP_Q8_0)."""
    p = "hy_v4_flash."
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0))
    layers = int(need("block_count")) - n_mtp
    emb = tensors.get("token_embd.weight") or sys.exit("GGUF has no token_embd.weight")
    swa_raw = list(need("attention.sliding_window_pattern"))
    if len(swa_raw) < layers:
        sys.exit(f"{p}attention.sliding_window_pattern has {len(swa_raw)} entries for {layers} layers")
    swa_pattern = [1 if bool(v) else 0 for v in swa_raw[:layers]]
    hc_raw = need("attention.head_count")
    if isinstance(hc_raw, list):
        sparse_heads = [int(hc_raw[i]) for i in range(layers) if not swa_pattern[i]]
        swa_heads = [int(hc_raw[i]) for i in range(layers) if swa_pattern[i]]
        n_head = sparse_heads[0] if sparse_heads else int(hc_raw[0])
        n_head_swa = swa_heads[0] if swa_heads else n_head
    else:
        n_head = int(hc_raw)
        n_head_swa = n_head
    qk_dim = int(need("attention.key_length_mla"))
    v_dim = int(need("attention.value_length_mla"))
    rope_dim = int(need("rope.dimension_count"))
    ff_raw = meta.get(p + "feed_forward_length", 0)
    inter = int(ff_raw[0] if isinstance(ff_raw, list) else ff_raw)
    exp_ff_raw = need("expert_feed_forward_length")
    moe_inter = int(exp_ff_raw[0] if isinstance(exp_ff_raw, list) else exp_ff_raw)
    clamp_raw = meta.get(p + "swiglu_clamp_exp", 10.0)
    if isinstance(clamp_raw, list):
        nonzero = [float(x) for x in clamp_raw if float(x) > 0.0]
        swiglu_limit = nonzero[0] if nonzero else 0.0
    else:
        swiglu_limit = float(clamp_raw)
    lead_dense = int(meta.get(p + "leading_dense_block_count", 1))
    theta_sparse = float(meta.get(p + "rope.freq_base", 10000000.0))
    theta_swa = float(meta.get(p + "rope.freq_base_swa", 10000.0))
    idx_topk = int(meta.get(p + "attention.indexer.top_k", 0))
    idx_kpool = int(meta.get(p + "attention.indexer.kpool", 4))
    text = {
        "architectures": ["HYV4FlashForCausalLM"],
        "model_type": "hy_v4_flash",
        "vocab_size": int(emb["dims"][1]),
        "hidden_size": int(need("embedding_length")),
        "num_hidden_layers": layers,
        "first_k_dense_replace": lead_dense,
        "intermediate_size": inter,
        "moe_intermediate_size": moe_inter,
        "num_attention_heads": n_head,
        "swa_num_attention_heads": n_head_swa,
        "num_key_value_heads": n_head,
        "q_lora_rank": int(need("attention.q_lora_rank")),
        "kv_lora_rank": int(need("attention.kv_lora_rank")),
        "qk_head_dim": qk_dim,
        "qk_nope_head_dim": qk_dim - rope_dim,
        "qk_rope_head_dim": rope_dim,
        "v_head_dim": v_dim,
        "swa_qk_head_dim": qk_dim,
        "swa_qk_nope_head_dim": qk_dim - rope_dim,
        "swa_qk_rope_head_dim": rope_dim,
        "swa_v_head_dim": v_dim,
        "sliding_window": int(need("attention.sliding_window")),
        "swa_pattern": swa_pattern,
        "layer_types": ["sliding_attention" if s else "deepseek_sparse_attention" for s in swa_pattern],
        "mlp_layer_types": ["dense" if i < lead_dense else "sparse" for i in range(layers)],
        "rms_norm_eps": float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5)),
        "max_position_embeddings": int(meta.get(p + "context_length", 1048576)),
        "rope_parameters": {
            "deepseek_sparse_attention": {"rope_type": "default", "rope_theta": theta_sparse},
            "sliding_attention": {"rope_type": "default", "rope_theta": theta_swa},
        },
        "enable_ihc": True,
        "hc_mult": int(need("hyper_connection.count")),
        "hc_eps": float(meta.get(p + "hyper_connection.epsilon", 1e-6)),
        "hc_magnitude": float(meta.get(p + "hyper_connection.magnitude", 2.0)),
        "gated_mla": True,
        "learnable_sink": True,
        "sandwich_norm": True,
        "use_mla": True,
        "n_routed_experts": int(need("expert_count")),
        "num_experts_per_tok": int(need("expert_used_count")),
        "n_shared_experts": int(meta.get(p + "expert_shared_count", 1)),
        "routed_expert_hidden_size": int(meta.get(p + "expert_latent_length", 0)),
        "routed_scaling_factor": float(meta.get(p + "expert_weights_scale", 1.0)),
        "norm_topk_prob": bool(meta.get(p + "expert_weights_norm", True)),
        "moe_router_use_sigmoid": True,
        "moe_router_enable_expert_bias": True,
        "swiglu_limit": swiglu_limit,
        "hidden_act": "silu",
        "tie_word_embeddings": "output.weight" not in tensors,
        "num_nextn_predict_layers": n_mtp,
        "use_dsa": idx_topk > 0,
        "use_compressed_indexer": idx_topk > 0,
        "index_topk": idx_topk,
        "index_n_heads": int(meta.get(p + "attention.indexer.head_count", 16)),
        "index_head_dim": int(meta.get(p + "attention.indexer.key_length", 128)),
        "compressed_indexer_compress_ratio": idx_kpool,
        "compressed_indexer_group_topk": idx_topk // idx_kpool if idx_kpool > 0 else 0,
        "compressed_indexer_candidate_topk": idx_topk,
        "compressed_indexer_select_tail": bool(meta.get(p + "attention.indexer.kpool_select_tail", True)),
    }
    if p + "ple.layers" in meta:
        ple_layers = [int(x) for x in meta[p + "ple.layers"]]
        n_head_ng = int(need("ple.heads_per_ngram"))
        head_dim_ng = int(need("embedding_length_per_layer_input"))
        text.update({
            "engram_layer_ids": [i + 1 for i in ple_layers],
            "engram_max_ngram_size": int(need("ple.ngram_size")),
            "engram_n_head_per_ngram": n_head_ng,
            "engram_n_embed_per_ngram": n_head_ng * head_dim_ng,
            "engram_pad_id": int(meta.get(p + "engram.pad_token_id", 0)),
        })
    cfg = {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "bos_token_id": int(meta.get("tokenizer.ggml.bos_token_id", 120000)),
        "eos_token_id": int(meta.get("tokenizer.ggml.eos_token_id", 120025)),
        "text_config": text,
    }
    return cfg, layers


def hy_v4_flash_engram(meta, cfg):
    """hy4_engram.json sidecar from hy_v4_flash GGUF metadata (0-based layer_ids)."""
    p = "hy_v4_flash."
    if p + "ple.layers" not in meta:
        return None
    need = lambda k: meta[p + k] if (p + k) in meta else sys.exit(f"GGUF metadata lacks {p + k}")
    ids = [int(x) for x in need("ple.layers")]
    if not ids:
        return None
    n = int(need("ple.ngram_size"))
    heads = int(need("ple.heads_per_ngram"))
    head_dim = int(need("embedding_length_per_layer_input"))
    per = (n - 1) * heads
    sizes = [int(x) for x in need("ple.head_vocab_sizes")]
    offs = [int(x) for x in need("ple.head_offsets")]
    mult = [int(x) for x in need("ple.layer_multipliers")]
    if len(sizes) != len(ids) * per or len(offs) != len(sizes) or len(mult) != len(ids) * n:
        sys.exit("hy_v4_flash: engram head sizes, offsets and multipliers are inconsistent")
    token_map = [int(x) for x in need("engram.token_map")]
    pad_tok = int(meta.get(p + "engram.pad_token_id", 0))
    pad_id = token_map[pad_tok] if 0 <= pad_tok < len(token_map) else 0
    return {
        "max_ngram_size": n,
        "n_heads": heads,
        "head_dim": head_dim,
        "pad_id": pad_id,
        "layer_ids": ids,
        "num_embeddings": [sum(sizes[i * per:(i + 1) * per]) for i in range(len(ids))],
        "primes": [[sizes[i * per + k * heads:i * per + (k + 1) * heads] for k in range(n - 1)] for i in range(len(ids))],
        "offsets": [offs[i * per:(i + 1) * per] for i in range(len(ids))],
        "multipliers": [[str(v) for v in mult[i * n:(i + 1) * n]] for i in range(len(ids))],
        "token_map": token_map,
    }


COPY_UNREAD = {"ergo", "qwen4exp", "qwen4moe", "nemochonk"}   # their engine does not read the colibri container (copy mode)
ARCHES = {"qwen35moe": qwen35moe_config, "qwen35": qwen35_config, "qwen3moe": qwen3moe_config, "qwen3": qwen3_config, "flint": flint_config, "muse-spark": muse_config, "muse-glimmer": muse_glimmer_config, "lfm3": lfm3_config, "deepseek4": deepseek4_config, "inkling": inkling_config, "inkling2": inkling2_config, "inkling2_loop": inkling2_loop_config, "glm5-next": glm5next_config, "glm-dsa": glmdsa_config, "mistral-large4": mistral_large4_config, "mimo2": mimo2_config, "ergo": ergo_config, "deepseek41": deepseek41_config, "nemochonk": nemochonk_config, "hy_v4_flash": hy_v4_flash_config, "kimi-k3": kimik3_config, "olmoe": olmoe_config, "qwen4exp": qwen4exp_config, "qwen4moe": qwen4exp_config}

# unsloth ships Qwen3.8-Flash-Next's MTP head apart, in an MTP/ folder of the repository:
# shared-* borrow token_embd and output from the model (the engine always does), the
# others carry copies. Their README recommends shared-Q8_0.
MTP_PREFERENCE = ("shared-Q8_0", "Q8_0", "shared-Q4_K_M", "Q4_K_M", "shared-BF16", "BF16")


def mtp_candidates(src):
    """mtp-*.gguf next to the model: its folder, the parent, an MTP/ folder in either; best first."""
    seen, found = set(), []
    for d in (src.parent, src.parent / "MTP", src.parent.parent, src.parent.parent / "MTP"):
        for f in sorted(d.glob("mtp-*.gguf")) if d.is_dir() else ():
            if f.resolve() not in seen:
                seen.add(f.resolve()); found.append(f)
    rank = lambda f: next((i for i, tag in enumerate(MTP_PREFERENCE) if f.name.endswith(f"-{tag}.gguf")), len(MTP_PREFERENCE))
    return sorted(found, key=rank)


def mtp_head_ok(path, meta, layers):
    """'' when path is an MTP head for this model (the model's architecture, qwen4exp, qwen35 or qwen35moe,
    one nextn layer at blk.<layers>), else why not."""
    arch = meta.get("general.architecture")
    p = f"{arch}."
    try:
        r = GGUFReader(str(path))
    except (GGUFError, OSError) as e:
        return str(e)
    try:
        hm, names = r.metadata, {t["name"] for t in r.tensors}
        if hm.get("general.architecture") != arch:
            return f"architecture {hm.get('general.architecture')!r}, not {arch}"
        if int(hm.get(p + "nextn_predict_layers", 0)) != 1:
            return "not one MTP layer (nextn_predict_layers)"
        for k in ("block_count", "embedding_length", "expert_count", "expert_feed_forward_length"):
            if p + k not in meta or isinstance(meta[p + k], list):   # a dense model has no experts; a value a layer (NemoChonk's)
                continue
            want = int(meta[p + k]) + (1 - int(meta.get(p + "nextn_predict_layers", 0)) if k == "block_count" else 0)
            if int(hm.get(p + k, -1)) != want:
                return f"{k} {hm.get(p + k)} does not match the model ({want})"
        if f"blk.{layers}.nextn.eh_proj.weight" not in names:
            return f"no blk.{layers}.nextn.eh_proj.weight"
        return ""
    finally:
        r.close()


def mimo_mtp_layers(path, meta, layers):
    """(n, '') when path holds MiMo's n MTP layers for this model (mimo2, nextn_predict_layers n at
    blk.<layers>.. after the model's), else (0, why not)."""
    try:
        r = GGUFReader(str(path))
    except (GGUFError, OSError) as e:
        return 0, str(e)
    try:
        hm, names = r.metadata, {t["name"] for t in r.tensors}
        if hm.get("general.architecture") != "mimo2":
            return 0, f"architecture {hm.get('general.architecture')!r}, not mimo2"
        n = int(hm.get("mimo2.nextn_predict_layers", 0))
        if n < 1 or int(hm.get("mimo2.block_count", -1)) - n != layers:
            return 0, f"{n} MTP layers after {int(hm.get('mimo2.block_count', -1)) - n} blocks, the model has {layers}"
        if int(hm.get("mimo2.embedding_length", -1)) != int(meta.get("mimo2.embedding_length", -2)):
            return 0, "another hidden size"
        missing = [f"blk.{layers + j}.nextn.eh_proj.weight" for j in range(n) if f"blk.{layers + j}.nextn.eh_proj.weight" not in names]
        if missing:
            return 0, f"no {missing[0]}"
        return n, ""
    finally:
        r.close()


DSPARK_PREFERENCE = ("Q8_0", "BF16")


# LFM3-VL's vision tower and projector ship as their own GGUF (mmproj-*.gguf, arch clip, projector
# lfm3vl): one next to the model is linked, the engine runs it through lfm3_vision.h.
# Mistral-Large-4's Pixtral tower too (projector pixtral): mistral_vision.h, its geometry for the
# gateway's tools/mistral_image.py in preprocessor_config.json beside the link. Inkling-2's
# (projector inkling2): st_gguf.h reads it under the checkpoint's model.visual.* names for
# inkling2_vision.h, and its geometry goes in config.json's vision_config.
# Inkling-2-Mini's mmproj names its projector inkling2v (llama.cpp's later name, the same tower).
# Qwen3.8 and Qwen4-35B-A3B's tower (projector qwen3vl_merger, unsloth's mmproj-*.gguf): qwen38
# reads it through qwen38_vision.h under llama.cpp's names, its geometry from config.json's
# vision_config, which write_qwen_vision_config takes from the mmproj; a tower with deepstack
# mergers (Qwen3-VL's) is another one.
MMPROJ_PROJECTORS = {"lfm3": "lfm3vl", "mistral-large4": "pixtral", "inkling2": ("inkling2", "inkling2v"),
                     "inkling2_loop": ("inkling2", "inkling2v"),
                     "qwen4exp": "qwen3vl_merger", "qwen4moe": "qwen3vl_merger",
                     "hy_v4_flash": "hy_v4_flash"}   # AngelSlim's mmproj-Hy4-flash-*.gguf, the engine's hy4_vision.h


def write_qwen_vision_config(out_dir, mmproj, meta):
    """config.json's vision_config, image_token_id and M-RoPE sections for qwen38, from the mmproj's
    numbers and the model's metadata. None when they are complete, else why the tower is left out
    (the directory then serves text only: the caller drops the link and says so)."""
    with GGUFReader(mmproj) as r:
        mm = r.metadata
        shapes = {t["name"]: [int(x) for x in t["dims"]] for t in r.tensors}   # ggml's order: columns first
    try:
        hidden = int(mm["clip.vision.embedding_length"])
        vc = {"depth": int(mm["clip.vision.block_count"]),
              "hidden_size": hidden,
              "intermediate_size": int(mm["clip.vision.feed_forward_length"]),
              "num_heads": int(mm["clip.vision.attention.head_count"]),
              "patch_size": int(mm["clip.vision.patch_size"]),
              "spatial_merge_size": int(mm.get("clip.vision.spatial_merge_size", 2)),
              "temporal_patch_size": 2 if "v.patch_embd.weight.1" in shapes else 1,
              "in_channels": 3,
              "out_hidden_size": int(mm["clip.vision.projection_dim"]),
              "num_position_embeddings": math.prod(shapes["v.position_embd.weight"]) // hidden,
              "hidden_act": "gelu_pytorch_tanh",
              "deepstack_visual_indexes": []}
    except KeyError as missing:
        return f"the mmproj lacks {missing}"
    cfg_path = Path(out_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text = cfg.get("text_config", cfg)
    if vc["out_hidden_size"] != text["hidden_size"]:
        return f"its rows are {vc['out_hidden_size']} wide, the model's {text['hidden_size']}"
    tokens = meta.get("tokenizer.ggml.tokens") or []
    image = next((i for i, t in enumerate(tokens) if t == "<|image_pad|>"), None)
    if image is None:
        return "the model's vocabulary has no <|image_pad|>"
    # llama.cpp writes the sections with a fourth (unused) one; transformers' default is [11, 11, 10]
    arch = meta.get("general.architecture")
    sections = meta.get(f"{arch}.rope.dimension_sections")
    rope = text.setdefault("rope_parameters", {})
    rotary = round(text["head_dim"] * float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0))))
    sections = [int(s) for s in list(sections)[:3]] if sections is not None else [11, 11, 10]
    if len(sections) != 3 or 2 * sum(sections) != rotary:   # the engine refuses such a config (q38_validate_cfg)
        return f"M-RoPE sections {sections} do not cover the {rotary} rotary dimensions"
    rope["mrope_section"] = sections
    rope["mrope_interleaved"] = True
    cfg["vision_config"] = vc
    cfg["image_token_id"] = image
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return None


def write_inkling2_vision_config(out_dir, mmproj):
    """config.json's vision_config, as Inkling-2's checkpoint has it, from the mmproj's numbers."""
    with GGUFReader(mmproj) as r:
        meta = r.metadata
        shapes = {t["name"]: [int(x) for x in t["dims"]] for t in r.tensors}   # ggml's order: columns first
    pos = shapes.get("v.position_embd.weight", [0, 32, 32])
    # the later names (Inkling-2-Mini's mmproj): spatial_merge_size, the projector's matrices mm.1 and mm.2
    vc = {"native_patch_size": int(meta["clip.vision.patch_size"]),
          "adapter_merge_size": int(meta.get("clip.vision.projector.scale_factor",
                                             meta.get("clip.vision.spatial_merge_size", 2))),
          "projection_hidden_dim": int((shapes.get("mm.up.weight") or shapes["mm.1.weight"])[1]),
          "hidden_size": int(meta["clip.vision.embedding_length"]),
          "num_hidden_layers": int(meta["clip.vision.block_count"]),
          "num_attention_heads": int(meta["clip.vision.attention.head_count"]),
          "intermediate_size": int(meta["clip.vision.feed_forward_length"]),
          # the table [D, G, G] in ggml's order, or [D, G * G] (Inkling-2-Mini's mmproj)
          "posemb_grid_size": int(pos[-1]) if len(pos) == 3 else math.isqrt(int(pos[-1])),
          "layer_norm_eps": float("%.7g" % float(meta.get("clip.vision.attention.layer_norm_epsilon", 1e-5)))}   # f32's 1e-5
    cfg_path = Path(out_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["vision_config"] = vc
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")


def write_pixtral_preprocessor(out_dir, mmproj):
    """preprocessor_config.json for tools/mistral_image.py, from the mmproj's own numbers."""
    with GGUFReader(mmproj) as r:
        meta = r.metadata
    conf = {"patch_size": int(meta["clip.vision.patch_size"]),
            "spatial_merge_size": int(meta.get("clip.vision.spatial_merge_size", 2)),
            "longest_edge": int(meta["clip.vision.image_size"]),
            "image_mean": [float(v) for v in meta["clip.vision.image_mean"]],
            "image_std": [float(v) for v in meta["clip.vision.image_std"]]}
    (Path(out_dir) / "preprocessor_config.json").write_text(json.dumps(conf, indent=1), encoding="utf-8")


def mmproj_of(path, arch):
    """Whether path is an mmproj this arch's engine reads: (True, '') or (False, why)."""
    try:
        with GGUFReader(path) as r:
            meta = r.metadata
            names = [t["name"] for t in r.tensors]
    except (OSError, GGUFError) as problem:
        return False, f"unreadable ({problem})"
    if meta.get("general.architecture") != "clip":
        return False, f"architecture {meta.get('general.architecture')!r}, not clip"
    # LFM3's file names it clip.vision.projector_type, Mistral's (Pixtral) clip.projector_type
    want, got = MMPROJ_PROJECTORS.get(arch), meta.get("clip.vision.projector_type") or meta.get("clip.projector_type")
    wants = want if isinstance(want, tuple) else (want,)
    if got not in wants:
        return False, f"projector {got!r}, {arch} reads {' or '.join(repr(w) for w in wants)}"
    if got == "qwen3vl_merger" and any(n.startswith("v.deepstack") for n in names):
        return False, "a tower with deepstack mergers (Qwen3-VL's), not this family's"
    return True, ""


def deepseek41_engram_of(path, meta):
    """Whether path is the engram table a deepseek41 GGUF without one reads: its own GGUF holding
    per_layer_token_embd of [head_dim, rows], the rows the heads' sizes in the model's metadata:
    (True, '') or (False, why)."""
    try:
        with GGUFReader(path) as r:
            t = next((t for t in r.tensors if t["name"] == "per_layer_token_embd.weight"), None)
    except (OSError, GGUFError) as problem:
        return False, f"unreadable ({problem})"
    if t is None:
        return False, "no per_layer_token_embd.weight"
    rows = sum(int(x) for x in meta.get("deepseek41.ple.head_vocab_sizes", []))
    dim = int(meta.get("deepseek41.embedding_length_per_layer_input", 0))
    if [int(x) for x in t["dims"][:2]] != [dim, rows]:
        return False, f"a table of {list(t['dims'])}, the model's heads want [{dim}, {rows}]"
    return True, ""


def deepseek41_engram_candidates(src):
    """engram-*.gguf next to the model: its folder, then the parent."""
    return [f for d in (src.parent, src.parent.parent) if d.is_dir() for f in sorted(d.glob("engram-*.gguf"))]


def mmproj_candidates(src):
    """mmproj-*.gguf next to the model: its folder, then the parent; BF16 and F16 first."""
    found = []
    for d in (src.parent, src.parent.parent):
        found += sorted(d.glob("mmproj*.gguf")) if d.is_dir() else []
    rank = lambda f: 0 if re.search(r"(?i)[-_.](bf16|f16|f32)\.gguf$", f.name) else 1
    return sorted(found, key=rank)


def dspark_candidates(src):
    """dspark-*.gguf next to the model, to name (main links one only with --mtp): its folder, the
    parent, a dspark/ folder in either; Q8_0 first."""
    seen, found = set(), []
    for d in (src.parent, src.parent / "dspark", src.parent.parent, src.parent.parent / "dspark"):
        for f in sorted(d.glob("dspark-*.gguf")) if d.is_dir() else ():
            if f.resolve() not in seen:
                seen.add(f.resolve()); found.append(f)
    rank = lambda f: next((i for i, tag in enumerate(DSPARK_PREFERENCE) if f.name.endswith(f"-{tag}.gguf")), len(DSPARK_PREFERENCE))
    return sorted(found, key=rank)


def dspark_head(path, meta):
    """(the text_config keys of DeepSeek V4.1's DSpark head, '') when path is one for this
    deepseek41 model (arch dflash: its stages as blk.<s>, its own tensors beside them), else
    (None, why not). The draft's noise token and Markov rank are the model's keys."""
    try:
        r = GGUFReader(str(path))
    except (GGUFError, OSError) as e:
        return None, str(e)
    try:
        hm, t = r.metadata, {x["name"]: x for x in r.tensors}
        if hm.get("general.architecture") != "dflash":
            return None, f"architecture {hm.get('general.architecture')!r}, not dflash"
        p, q = "dflash.", "deepseek41."
        for k in ("embedding_length", "attention.head_count", "attention.key_length", "attention.q_lora_rank",
                  "attention.output_lora_rank", "attention.output_group_count", "attention.sliding_window",
                  "expert_feed_forward_length", "hyper_connection.count"):
            if int(hm.get(p + k, -1)) != int(meta.get(q + k, -2)):
                return None, f"{k} {hm.get(p + k)} does not match the model's {meta.get(q + k)}"
        for k, mk in (("expert_count", "dspark.expert_count"), ("expert_used_count", "dspark.expert_used_count"),
                      ("block_size", "dspark.block_size")):
            if mk and q + mk in meta and int(hm.get(p + k, -1)) != int(meta[q + mk]):
                return None, f"{k} {hm.get(p + k)} does not match the model's dspark.{k.split('.')[-1]} {meta[q + mk]}"
        targets = [int(x) for x in hm.get(p + "target_layers") or []]
        if q + "dspark.target_layers" in meta and targets != [int(x) for x in meta[q + "dspark.target_layers"]]:
            return None, "its target layers are not the model's"
        stages = int(hm.get(p + "block_count", 0))
        if stages < 1 or not targets or (q + "dspark.noise_token_id") not in meta:
            return None, "no stages, no target layers, or the model has no dspark.noise_token_id"
        need = ["fc.weight", "enc.output_norm.weight", "output_norm.weight", "conf_proj.weight",
                "markov_w1.weight", "markov_w2.weight"] + [f"blk.{s}.ffn_gate_exps.weight" for s in range(stages)]
        if any(n not in t for n in need):
            return None, f"no {next(n for n in need if n not in t)}"
        if int(t["fc.weight"]["dims"][0]) != len(targets) * int(meta[q + "embedding_length"]):
            return None, "fc.weight does not read its target layers"
        rank = int(t["markov_w1.weight"]["dims"][0])
        if q + "dspark.markov_rank" in meta and rank != int(meta[q + "dspark.markov_rank"]):
            return None, f"a Markov rank of {rank}, the model's {meta[q + 'dspark.markov_rank']}"
        return {"n_mtp_layers": stages, "dspark_block_size": int(hm[p + "block_size"]),
                "dspark_noise_token_id": int(meta[q + "dspark.noise_token_id"]),
                "dspark_target_layer_ids": targets, "dspark_markov_rank": rank,
                "dspark_n_routed_experts": int(hm[p + "expert_count"]),
                "dspark_n_activated_experts": int(hm[p + "expert_used_count"])}, ""
    finally:
        r.close()


# ------------------------------------------------------------- tokenizer
# The pre-tokenizer of a GGUF tokenizer, by llama.cpp's name for it (tokenizer.ggml.pre ->
# llama-vocab.cpp's regex_exprs), in the shape the checkpoint's tokenizer.json gives it.
DEEPSEEK_SPLITS = ["\\p{N}{1,3}", "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
                   "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|"
                   " ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"]
# o200k (GPT-4o's), as Inkling's tokenizer.json has it; llama.cpp's "inkling" pre-type is the
# same split written with lookaheads
O200K_SPLITS = ["[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
                "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
                "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"]
# cl100k's, as GLM-5.3-Flash's tokenizer.json has it (llama.cpp's "glm4")
CL100K_SPLITS = ["(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|"
                 "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"]
# Kimi's tiktoken split (tools/k3_tokenizer.py's PAT, one regex as tiktoken applies it)
KIMI_SPLITS = ["|".join([
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])]
# Flint's (RecursiveSI/flint tokenizer.json): digits by three and the CJK runs split out first,
# then o200k's letter rules with punctuation and symbols as their own class
FLINT_SPLITS = ["\\p{N}{1,3}", "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
                "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
                "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
                " ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"]
# Mistral's Tekken (tekken-num3, Mistral-Large-4's tokenizer.json): o200k's letter runs without the
# contractions, numbers in groups of three counted from their end
TEKKEN_NUM3_SPLITS = [r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
                      r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
                      r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"]
# Qwen4's (Qwen/Qwen4-35B-A3B tokenizer-compat/tokenizer.json): Qwen2/Qwen3.5 split + ignore_merges
QWEN4_SPLITS = [r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"]
PRE_SPLITS = {"glm4": CL100K_SPLITS, "lfm2": CL100K_SPLITS, "tekken-num3": TEKKEN_NUM3_SPLITS, "tekken": TEKKEN_NUM3_SPLITS, "flint": FLINT_SPLITS, "kimi-k2": KIMI_SPLITS, "deepseek-v3": DEEPSEEK_SPLITS, "joyai-llm": DEEPSEEK_SPLITS,
              "hunyuan-dense": DEEPSEEK_SPLITS, "hy_v4": DEEPSEEK_SPLITS,
              "inkling": O200K_SPLITS, "gpt-4o": O200K_SPLITS, "qwen4": QWEN4_SPLITS}
# BPE options of the tokenizer.json a family ships (the GGUF does not carry them)
PRE_MODEL = {"inkling": {"ignore_merges": True}, "gpt-4o": {"ignore_merges": True}, "glm4": {"ignore_merges": True},
             "lfm2": {"ignore_merges": True}, "tekken-num3": {"ignore_merges": True}, "tekken": {"ignore_merges": True}, "qwen4": {"ignore_merges": True}}


def pre_tokenizer(pre):
    splits = PRE_SPLITS.get(pre or "")
    if not splits:   # the default: ByteLevel's own (GPT-2) regex
        return {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True}
    return {"type": "Sequence", "pretokenizers":
            [{"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": False} for r in splits] +
            [{"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}


def spm_merges_from_scores(toks, kinds, scores):
    """The BPE merges of a GGUF that carries only the pieces' scores (llama.cpp's SentencePiece
    form), rebuilt as HF's SentencePieceExtractor builds them: every split of a normal piece into
    two pieces of the vocabulary, the splits of one piece by their halves' ids, all of them by the
    piece's score, highest first. On Ergo's IQ2_XXS GGUF they are the 549,662 merges of the
    release's tokenizer.json, in its order."""
    vocab = {t: i for i, t in enumerate(toks)}
    merges = []
    for piece, i in vocab.items():
        if kinds[i] != 1:
            continue
        local = [(piece[:k], piece[k:]) for k in range(1, len(piece)) if piece[:k] in vocab and piece[k:] in vocab]
        local.sort(key=lambda m: (vocab[m[0]], vocab[m[1]]))
        merges.extend((a, b, float(scores[i])) for a, b in local)
    merges.sort(key=lambda m: m[2], reverse=True)
    return [[a, b] for a, b, _ in merges]   # pairs, not "a b": a piece may hold a space


def spm_tokenizer_files(meta):
    """A SentencePiece-style BPE (llama.cpp's "llama" model with merges, Amazon Ergo's) as HF
    writes it: spaces to U+2581 by a Replace normalizer, no pre-tokenizer, the merges over
    characters, byte_fallback on the <0xXX> tokens, CONTROL tokens (type 3) matched on the raw
    text and USER_DEFINED ones (type 4: runs of U+2581, newlines, tabs, tags) after the
    normalizer, every token in model.vocab as the checkpoint has it. tok.h reads it (spm)."""
    toks = meta["tokenizer.ggml.tokens"]
    types = meta.get("tokenizer.ggml.token_type") or [1] * len(toks)
    kinds = [int(types[i]) if i < len(types) else 1 for i in range(len(toks))]
    vocab = {t: i for i, t in enumerate(toks)}
    # llama.cpp's converter writes Ergo's normalized added tokens (runs of U+2581, newlines and
    # tabs, tags) as NORMAL: they are the ids before the byte tokens that are not CONTROL, and the
    # unknown token is a special one, as in the release's tokenizer.json
    first_byte = vocab.get("<0x00>", 0)
    kinds = [4 if k == 1 and i < first_byte else 3 if k == 2 else k for i, k in enumerate(kinds)]
    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": kinds[i] == 4, "special": kinds[i] == 3}
             for i, t in enumerate(toks) if kinds[i] in (3, 4)]
    unk = meta.get("tokenizer.ggml.unknown_token_id")
    merges = list(meta.get("tokenizer.ggml.merges") or []) or spm_merges_from_scores(toks, kinds, meta["tokenizer.ggml.scores"])
    tok = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
           "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
           "pre_tokenizer": None, "post_processor": None,
           "decoder": {"type": "Sequence", "decoders": [
               {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
               {"type": "ByteFallback"}, {"type": "Fuse"}]},
           "model": {"type": "BPE", "dropout": None,
                     "unk_token": toks[int(unk)] if unk is not None else None,
                     "continuing_subword_prefix": None, "end_of_word_suffix": None, "fuse_unk": True,
                     "byte_fallback": True, "ignore_merges": False,
                     "vocab": vocab, "merges": merges}}
    ids = {k: meta.get(f"tokenizer.ggml.{k}_token_id") for k in ("bos", "eos", "padding")}
    name = lambda i: toks[int(i)] if i is not None and int(i) < len(toks) else None
    tcfg = {"chat_template": meta.get("tokenizer.chat_template"),
            "bos_token": name(ids["bos"]), "eos_token": name(ids["eos"]), "pad_token": name(ids["padding"]),
            "add_bos_token": bool(meta.get("tokenizer.ggml.add_bos_token", False))}
    eos = [int(ids["eos"])] if ids["eos"] is not None else []
    for k in ("eot", "eom"):
        i = meta.get(f"tokenizer.ggml.{k}_token_id")
        if i is not None and int(i) not in eos:
            eos.append(int(i))
    for i in meta.get("tokenizer.ggml.eog_token_ids") or []:
        if int(i) not in eos:
            eos.append(int(i))
    if "<eos>" in vocab and vocab["<eos>"] not in eos:   # Ergo's generation_config ends on <eos> and <ctrl100>
        eos.append(vocab["<eos>"])
    gen = {"eos_token_id": eos, "bos_token_id": ids["bos"], "pad_token_id": ids["padding"]}
    return tok, tcfg, gen


def tokenizer_files(meta):
    """tokenizer.json in HF's shape: added tokens (token_type 3 CONTROL = special,
    4 USER_DEFINED = not special) live only in added_tokens, the rest in
    model.vocab, as in the checkpoints the GGUF was converted from."""
    toks = meta.get("tokenizer.ggml.tokens")
    if not toks:
        sys.exit("GGUF carries no tokenizer (tokenizer.ggml.tokens)")
    model = meta.get("tokenizer.ggml.model", "gpt2")
    if model == "llama" and (meta.get("tokenizer.ggml.merges") or meta.get("tokenizer.ggml.scores")):
        if meta.get("tokenizer.ggml.add_space_prefix", True):
            sys.exit("tokenizer model 'llama' with a space prefix (Llama-2's SentencePiece): not supported")
        return spm_tokenizer_files(meta)
    # antirez's DwarfStar GGUF of Amazon Ergo: the same SentencePiece-style BPE, its merges and the
    # added tokens typed (105 CONTROL, 144 USER_DEFINED), named "bpe" with Ergo's pre-tokenizer: the
    # tokenizer.json it gives is the release's (vocab, the 549,662 merges, the 249 added tokens)
    if model == "bpe" and meta.get("tokenizer.ggml.pre") == "ergo" and meta.get("tokenizer.ggml.merges"):
        return spm_tokenizer_files(meta)
    if model != "gpt2":
        sys.exit(f"tokenizer model {model!r} is not byte-level BPE (gpt2): not supported")
    types = meta.get("tokenizer.ggml.token_type") or [1] * len(toks)
    kinds = [int(types[i]) if i < len(types) else 1 for i in range(len(toks))]
    # the added tokens past the BPE vocabulary; one inside it (DeepSeek's <｜begin▁of▁sentence｜>)
    # is in model.vocab as well, as the checkpoint has it
    tail = len(toks)
    while tail > 0 and kinds[tail - 1] in (3, 4):
        tail -= 1
    vocab, added = {}, []
    for i, t in enumerate(toks):
        if kinds[i] in (3, 4):
            added.append({"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": kinds[i] == 3})
        if kinds[i] not in (3, 4) or i < tail:
            vocab[t] = i
    merges = list(meta.get("tokenizer.ggml.merges") or [])
    tok = {"version": "1.0", "added_tokens": added,
           "pre_tokenizer": pre_tokenizer(meta.get("tokenizer.ggml.pre")),
           "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
           "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                     "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                     **PRE_MODEL.get(meta.get("tokenizer.ggml.pre") or "", {}),
                     "vocab": vocab, "merges": merges}}
    ids = {k: meta.get(f"tokenizer.ggml.{k}_token_id") for k in ("bos", "eos", "padding")}
    name = lambda i: toks[int(i)] if i is not None and int(i) < len(toks) else None
    tcfg = {"chat_template": meta.get("tokenizer.chat_template"),
            "bos_token": name(ids["bos"]), "eos_token": name(ids["eos"]), "pad_token": name(ids["padding"]),
            "add_bos_token": bool(meta.get("tokenizer.ggml.add_bos_token", False))}
    eos = [int(ids["eos"])] if ids["eos"] is not None else []
    for k in ("eot", "eom"):   # end of turn, end of message (GLM's <|user|>, <|observation|>)
        i = meta.get(f"tokenizer.ggml.{k}_token_id")
        if i is not None and int(i) not in eos:
            eos.append(int(i))
    for i in meta.get("tokenizer.ggml.eog_token_ids") or []:   # every end of generation (Flint's four)
        if int(i) not in eos:
            eos.append(int(i))
    for extra in ("<|endoftext|>", "<|im_end|>"):
        if extra in toks and toks.index(extra) not in eos:
            eos.append(toks.index(extra))
    gen = {"eos_token_id": eos, "bos_token_id": ids["bos"], "pad_token_id": ids["padding"]}
    return tok, tcfg, gen


# ------------------------------------------------------------ copy mode
def write_packed(parts, readers, meta, tensors, layers, out_path):
    n_exp = None
    kinds = ("gate", "up", "down")
    per_layer = []   # (tensors, bytes per expert, stride) of a layer with routed experts, else None
    for L in range(layers):
        ts = [tensors.get(f"blk.{L}.ffn_{k}_exps.weight") for k in kinds]
        if all(t is None for t in ts):   # a dense layer: nothing to pack
            per_layer.append(None)
            continue
        if any(t is None for t in ts):
            sys.exit(f"layer {L}: fused expert tensors missing")
        e = int(ts[0]["dims"][2])
        if n_exp and e != n_exp:
            sys.exit(f"layer {L}: {e} experts, the layers before {n_exp}")
        n_exp = n_exp or e
        eb = [t["nbytes"] // e for t in ts]
        stride = (sum(eb) + ALIGN - 1) // ALIGN * ALIGN
        per_layer.append((ts, eb, stride))
    if not n_exp:
        sys.exit("--mode copy: this model has no routed experts to pack; --mode link reads it in place")
    expert_names = {f"blk.{L}.ffn_{k}_exps.weight" for L, pl in enumerate(per_layer) if pl for k in kinds}
    dense = [t for n, t in tensors.items() if n not in expert_names]

    kv, n_kv, _ = kv_section(parts[0])
    extra = []

    def kv_str(k, v):
        kb, vb = k.encode(), v.encode()
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", T_STRING, len(vb)) + vb

    def kv_arr(k, et, fmt, vals):
        kb = k.encode()
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", T_ARRAY, et, len(vals)) + b"".join(struct.pack(fmt, v) for v in vals)

    extra.append(kv_str("colibri.layout", LAYOUT))
    extra.append(kv_str("colibri.source", os.path.basename(str(parts[0]))))
    # per layer: the three matrices' types, bytes and [cols, rows]; a dense layer's are 0
    none = ([None] * 3, [0] * 3, 0)
    extra.append(kv_arr("colibri.expert_types", T_UINT32, "<I", [t["ggml_type"] if t else 0 for ts, _, _ in (pl or none for pl in per_layer) for t in ts]))
    extra.append(kv_arr("colibri.expert_bytes", T_UINT64, "<Q", [b for _, eb, _ in (pl or none for pl in per_layer) for b in eb]))
    extra.append(kv_arr("colibri.expert_stride", T_UINT64, "<Q", [s for _, _, s in (pl or none for pl in per_layer)]))
    extra.append(kv_arr("colibri.expert_dims", T_UINT64, "<Q", [int(d) for ts, _, _ in (pl or none for pl in per_layer)
                                                                for t in ts for d in ((t["dims"][0], t["dims"][1]) if t else (0, 0))]))

    # tensor infos: dense tensors as they were, then one packed tensor per layer
    infos, offsets, off = [], [], 0
    def align(x, a): return (x + a - 1) // a * a
    for t in dense:
        off = align(off, ALIGN)
        infos.append((t["name"], t["dims"], t["ggml_type"])); offsets.append(off); off += t["nbytes"]
    packed = [(L, pl) for L, pl in enumerate(per_layer) if pl]
    for L, (ts, eb, stride) in packed:
        off = align(off, ALIGN)
        infos.append((f"blk.{L}.ffn_exps_colibri", [stride, n_exp], GGML_I8)); offsets.append(off); off += stride * n_exp
    total = off

    def info_bytes():
        b = b""
        for (name, dims, typ), o in zip(infos, offsets):
            nb = name.encode()
            b += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", int(d)) for d in dims)
            b += struct.pack("<IQ", typ, o)
        return b

    # pad the header with a string key so the data section starts on a 4 KiB
    # boundary: every tensor offset is a multiple of 4 KiB, so every expert
    # slot is 4 KiB-aligned in the FILE, not only relative to the data start
    base = 24 + len(kv) + sum(len(e) for e in extra) + len(info_bytes())
    pad_key = b"colibri.pad"
    fixed = 8 + len(pad_key) + 4 + 8
    padlen = (-(base + fixed)) % ALIGN
    extra.append(kv_str("colibri.pad", " " * padlen))
    header = b"GGUF" + struct.pack("<IQQ", 3, len(infos), n_kv + len(extra)) + kv + b"".join(extra) + info_bytes()
    assert len(header) % ALIGN == 0, len(header)

    tmp = Path(str(out_path) + ".tmp")
    with open(tmp, "wb") as out:
        out.write(header)
        data0 = len(header)
        fds = [open(p, "rb") for p in parts]
        def copy(part, src, n, dst):
            out.seek(dst); f = fds[part]; f.seek(src)
            while n:
                chunk = f.read(min(n, 64 << 20))
                if not chunk:
                    sys.exit("source GGUF ended early")
                out.write(chunk); n -= len(chunk)
        done = 0
        for t, o in zip(dense, offsets):
            copy(t["part"], t["abs_offset"], t["nbytes"], data0 + o)
        for j, (L, (ts, eb, stride)) in enumerate(packed):
            o = offsets[len(dense) + j]
            for e in range(n_exp):
                slot = data0 + o + e * stride; inner = 0
                for t, b in zip(ts, eb):
                    copy(t["part"], t["abs_offset"] + e * b, b, slot + inner); inner += b
            done += 1
            print(f"\r  experts repacked: layer {done}/{len(packed)}", end="", flush=True)
        out.truncate(data0 + total)
        for f in fds: f.close()
    print()
    os.replace(tmp, out_path)
    return data0 + total


# ------------------------------------------------------------- Qwen-Image-2.1
# unsloth's Qwen-Image-2.1 denoisers (unsloth/Qwen-Image-2.1-GGUF and its Turbo) carry no
# metadata at all: the file is recognized by its tensors (the checkpoint's names under
# "model.diffusion_model.", each block's gate and proj fused in one img_mlp.gate_up). The
# folder written around it is the diffusers pipeline's (model_index.json, each part's config),
# the denoiser read from the GGUF in place (transformer/gguf.json, st_gguf.h's qwen_image map),
# the text encoder from a Qwen3-VL-8B-Instruct GGUF (text_encoder/gguf.json, the qwen3vl map;
# its language model is Qwen-Image-2.1's text encoder byte for byte) or from an official
# checkpoint's folder, the VAE copied from its safetensors file or read from an official folder.
QIMG_PREFIX = "model.diffusion_model."
# Qwen/Qwen-Image-2.1-Turbo's model_index.json: the eight sigmas it was distilled on
QIMG_TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
QIMG_SCHED = {"_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 256, "base_shift": 0.5,
              "invert_sigmas": False, "max_image_seq_len": 8192, "max_shift": 0.9, "num_train_timesteps": 1000,
              "shift": 1.0, "shift_terminal": 0.02, "stochastic_sampling": False, "time_shift_type": "exponential",
              "use_beta_sigmas": False, "use_dynamic_shifting": True, "use_exponential_sigmas": False,
              "use_karras_sigmas": False}
QIMG_SCHED_TURBO = dict(QIMG_SCHED, shift_terminal=None, use_dynamic_shifting=False)
QIMG_VAE = {"_class_name": "AutoencoderKLQwenImage21", "attn_scales": [], "base_dim": 96, "decoder_base_dim": 144,
            "dim_mult": [1, 2, 4, 8, 8], "dropout": 0.0, "in_channels": 4, "is_residual": True,
            "latents_mean": [0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177,
                             -0.651, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363, 2.021, 0.0472, 0.932, 2.0087, 2.4954,
                             -0.1391, -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036,
                             -1.9955, -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914,
                             -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.096, -1.326,
                             -2.0211, -5.0179, 0.5275, 4.0162, 1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547,
                             -1.7121, -0.1562, 0.0304],
            "latents_std": [3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791, 3.0785, 3.65, 3.9308,
                            3.0904, 2.8778, 3.7675, 3.732, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454,
                            3.0988, 4.2489, 3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467, 3.9037,
                            3.2947, 5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819,
                            3.8527, 3.8312, 3.5605, 4.3875, 3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408,
                            3.4959, 3.8747, 3.7608, 3.5735, 3.149, 3.7662, 3.6746, 3.4563, 3.8161],
            "num_res_blocks": 2, "out_channels": 4, "patch_size": None, "scale_factor_spatial": 16,
            "scale_factor_temporal": 8, "temperal_downsample": [False, True, True, True], "z_dim": 64}
QIMG_PIPELINE = {"_class_name": "QwenImage21Pipeline", "processor": ["transformers", "Qwen3VLProcessor"],
                 "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                 "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"],
                 "transformer": ["diffusers", "QwenImage21Transformer2DModel"],
                 "vae": ["diffusers", "AutoencoderKLQwenImage21"]}
# Qwen-Image-2.1's processor/tokenizer.json: Qwen2's split (digits one at a time) and NFC
QWEN2_PRE = {"type": "Sequence", "pretokenizers": [
    {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+"
                                           "[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
     "behavior": "Isolated", "invert": False},
    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]}
QIMG_TE_PREFERENCE = ("UD-Q4_K_XL", "Q4_K_M", "UD-Q5_K_XL", "Q5_K_M", "Q6_K", "UD-Q6_K_XL", "Q8_0", "BF16")


def qimg_name(name):
    return name[len(QIMG_PREFIX):] if name.startswith(QIMG_PREFIX) else name


def qwen_image_blocks(tensors):
    """The block count when the tensors are Qwen-Image-2.1's denoiser (unsloth's names, or the
    checkpoint's), else 0."""
    names = {qimg_name(n) for n in tensors}
    if not {"img_in.weight", "txt_in.text_norm.weight", "proj_out.weight", "modulation.1.weight"} <= names:
        return 0
    blocks = {int(m.group(1)) for n in names if (m := re.match(r"transformer_blocks\.(\d+)\.", n))}
    return len(blocks) if blocks and blocks == set(range(len(blocks))) else 0


def qwen_image_dit_config(tensors):
    """transformer/config.json from the tensors' shapes: the official checkpoint's values, the
    shapes the engine checks (dit_config) checked here first."""
    t = {qimg_name(n): v for n, v in tensors.items()}

    def shape(n):   # rows first, as safetensors
        if n not in t:
            sys.exit(f"denoiser GGUF: no tensor {n}")
        return list(reversed(t[n]["dims"]))
    layers = qwen_image_blocks(tensors)
    dim, in_ch = shape("img_in.weight")
    hd = shape("transformer_blocks.0.attn.norm_q.weight")[0]
    ctx = shape("txt_in.in_layer.weight")[1]
    out_ch = shape("proj_out.weight")[0]
    gu = "transformer_blocks.0.img_mlp.gate_up.weight"
    mlp2 = shape(gu)[0] if gu in t else 2 * shape("transformer_blocks.0.img_mlp.gate_layer.weight")[0]
    # the three RoPE axes (16, 56, 56) fill a head of 128: what the checkpoint was trained with
    if hd != 128 or dim % hd or mlp2 % (2 * dim) or out_ch != in_ch:
        sys.exit(f"denoiser GGUF: dim {dim}, head {hd}, mlp {mlp2 // 2}, channels {in_ch}/{out_ch}: "
                 f"not Qwen-Image-2.1's shapes")
    for n in ("transformer_blocks.0.attn.to_q.weight", "modulation.1.weight"):
        if shape(n)[-1] != dim:
            sys.exit(f"denoiser GGUF: {n} is {shape(n)}, the model's width is {dim}")
    return {"_class_name": "QwenImage21Transformer2DModel", "attention_head_dim": hd, "axes_dims_rope": [16, 56, 56],
            "causal_condition": True, "context_in_dim": ctx, "eps": 1e-06, "in_channels": in_ch,
            "mlp_ratio": mlp2 // (2 * dim), "num_attention_heads": dim // hd, "num_layers": layers,
            "out_channels": out_ch, "patch_size": 1}


def qwen3vl_text_encoder(path, width):
    """(config.json, tokenizer.json, tokenizer_config.json) of a Qwen3-VL GGUF as Qwen-Image's
    text encoder, or exit saying why it is not one. width: the denoiser's context_in_dim."""
    try:
        with GGUFReader(str(path), header_only=bool(os.environ.get("GGUF_CHECK"))) as r:
            meta, names = r.metadata, {t["name"]: t for t in r.tensors}
    except (GGUFError, OSError) as e:
        sys.exit(f"--text-encoder {path}: {e}")
    if meta.get("general.architecture") != "qwen3vl":
        sys.exit(f"--text-encoder {path}: architecture {meta.get('general.architecture')!r}, not qwen3vl "
                 f"(Qwen3-VL-8B-Instruct's GGUF, unsloth/Qwen3-VL-8B-Instruct-GGUF)")
    p = "qwen3vl."
    try:
        hidden, layers = int(meta[p + "embedding_length"]), int(meta[p + "block_count"])
        heads, kv = int(meta[p + "attention.head_count"]), int(meta[p + "attention.head_count_kv"])
        hd = int(meta.get(p + "attention.key_length", hidden // heads))
        ff, theta = int(meta[p + "feed_forward_length"]), float(meta[p + "rope.freq_base"])
        eps = float(meta[p + "attention.layer_norm_rms_epsilon"])
    except KeyError as e:
        sys.exit(f"--text-encoder {path}: no {e.args[0]} in its metadata")
    if hidden != width:
        sys.exit(f"--text-encoder {path}: {hidden} wide, the denoiser reads {width} (Qwen3-VL-8B-Instruct)")
    emb = names.get("token_embd.weight")
    if not emb or "blk.0.attn_q.weight" not in names:
        sys.exit(f"--text-encoder {path}: no token_embd.weight / blk.0.attn_q.weight")
    vocab = int(emb["dims"][1])
    text = {"model_type": "qwen3_vl_text", "hidden_size": hidden, "num_hidden_layers": layers,
            "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "intermediate_size": ff,
            "vocab_size": vocab, "rms_norm_eps": float(f"{eps:.6g}"), "rope_theta": theta, "hidden_act": "silu"}
    cfg = {"architectures": ["Qwen3VLForConditionalGeneration"], "model_type": "qwen3_vl", "text_config": text}
    tok, tcfg, _ = tokenizer_files(meta)
    tok["normalizer"] = {"type": "NFC"}
    tok["pre_tokenizer"] = QWEN2_PRE
    tok["decoder"] = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    tok["model"].update(continuing_subword_prefix="", end_of_word_suffix="", ignore_merges=False)
    return cfg, tok, tcfg


def qwen_image_te_candidates(src):
    """Qwen3-VL-8B-Instruct GGUFs next to the denoiser (its folder, then the parent), best first."""
    seen, found = set(), []
    for d in (src.parent, src.parent.parent):
        for f in sorted(d.glob("*.gguf")) if d.is_dir() else ():
            if re.search(r"qwen3-vl-8b", f.name, re.I) and not f.name.lower().startswith("mmproj") and f.resolve() not in seen:
                seen.add(f.resolve()); found.append(f)
    rank = lambda f: next((i for i, tag in enumerate(QIMG_TE_PREFERENCE) if f.name.endswith(f"-{tag}.gguf")), len(QIMG_TE_PREFERENCE))
    return sorted(found, key=rank)


def qwen_image_vae_file(path):
    """'' when path is the VAE as diffusers names it (unsloth/Qwen-Image-2.1-FP8's
    qwen_image_2.1_vae_bf16.safetensors, the official checkpoint's vae/), else why not."""
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 1 << 26:
                return "not a safetensors file"
            head = json.loads(f.read(n))
    except (OSError, ValueError, struct.error) as e:
        return str(e)
    if "decoder.conv_in.weight" in head and "post_quant_conv.weight" in head:
        z = head["post_quant_conv.weight"]["shape"][0]
        return "" if z == 64 else f"z_dim {z}, not 64"
    if "decoder.conv1.weight" in head:
        return ("ComfyUI's layout of the VAE (Comfy-Org); this engine reads the diffusers one: "
                "vae/qwen_image_2.1_vae_bf16.safetensors from unsloth/Qwen-Image-2.1-FP8")
    return "not Qwen-Image-2.1's VAE"


def qwen_image_vae_candidates(src):
    found = []
    for d in (src.parent, src.parent / "vae", src.parent.parent, src.parent.parent / "vae"):
        for f in sorted(d.glob("*.safetensors")) if d.is_dir() else ():
            if "vae" in f.name.lower() or d.name == "vae":
                found.append(f)
    return found


def qwen_image_official(path):
    """An official Qwen-Image-2.1 (or Turbo) diffusers folder: path, or None."""
    p = Path(path)
    try:
        idx = json.loads((p / "model_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return p if isinstance(idx, dict) and idx.get("_class_name") == "QwenImage21Pipeline" and not (p / "gguf.json").exists() else None


def import_qwen_image(args, src, parts, tensors):
    layers = qwen_image_blocks(tensors)
    dit = qwen_image_dit_config(tensors)
    variant = args.variant if args.variant != "auto" else ("turbo" if "turbo" in src.name.lower() else "base")
    out = args.out
    if args.mode == "copy":
        sys.exit("--mode copy: the image engine reads its GGUFs in place; --mode link (lossless, no copy) is the way")
    for sub in ("transformer", "scheduler"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    index = dict(QIMG_PIPELINE)
    parts_map, notes = {}, {}
    # the text encoder: a Qwen3-VL GGUF (given, or found next to the denoiser), or an official folder
    te = args.text_encoder
    official = None
    if te is None:
        te = next(iter(qwen_image_te_candidates(src)), None)
    if te is not None and Path(te).is_dir():
        official = qwen_image_official(te) or qwen_image_official(Path(te).parent)
        if not official:
            sys.exit(f"--text-encoder {te}: a folder must be an official Qwen-Image-2.1 checkpoint "
                     f"(model_index.json, text_encoder/, processor/)")
        parts_map["text_encoder"] = str((official / "text_encoder").resolve())
        tok_dir = official / "processor" if (official / "processor" / "tokenizer.json").is_file() else official / "tokenizer"
        parts_map["processor"] = str(tok_dir.resolve())
        notes["text_encoder"] = str(official.resolve())
    elif te is not None:
        cfg, tok, tcfg = qwen3vl_text_encoder(te, dit["context_in_dim"])
        (out / "text_encoder").mkdir(exist_ok=True)
        (out / "processor").mkdir(exist_ok=True)
        (out / "text_encoder" / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        (out / "text_encoder" / "gguf.json").write_text(json.dumps(
            {"format": "colibri-gguf-v1", "gguf": str(Path(te).resolve()), "mode": "link", "arch": "qwen3vl", "parts": 1,
             "size": Path(te).stat().st_size}, indent=1), encoding="utf-8")
        (out / "processor" / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
        (out / "processor" / "tokenizer_config.json").write_text(json.dumps(tcfg, ensure_ascii=False, indent=1), encoding="utf-8")
        notes["text_encoder"] = str(Path(te).resolve())
    else:
        sys.exit("no text encoder: pass --text-encoder with a Qwen3-VL-8B-Instruct GGUF (unsloth/Qwen3-VL-8B-Instruct-GGUF, "
                 "the denoiser's README names Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf) or an official Qwen-Image-2.1 folder; "
                 "one next to the denoiser is found by itself")
    # the VAE: a safetensors file (copied: 0.7 GB), or an official folder's vae/
    vae = args.vae
    if vae is None and official:
        vae = official
    if vae is None:
        for cand in qwen_image_vae_candidates(src):
            if not qwen_image_vae_file(cand):
                vae = cand; break
    if vae is not None and Path(vae).is_dir():
        o = qwen_image_official(vae)
        vd = (o / "vae") if o else Path(vae)
        if not (vd / "config.json").is_file():
            sys.exit(f"--vae {vae}: no vae/config.json (an official Qwen-Image-2.1 folder, or its vae/)")
        parts_map["vae"] = str(vd.resolve())
        notes["vae"] = str(vd.resolve())
    elif vae is not None:
        why = qwen_image_vae_file(vae)
        if why:
            sys.exit(f"--vae {vae}: {why}")
        (out / "vae").mkdir(exist_ok=True)
        dst = out / "vae" / "diffusion_pytorch_model.safetensors"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        try:
            os.link(vae, dst)   # the same drive: no copy
        except OSError:
            import shutil
            shutil.copyfile(vae, dst)
        (out / "vae" / "config.json").write_text(json.dumps(QIMG_VAE, indent=1), encoding="utf-8")
        notes["vae"] = str(Path(vae).resolve())
    else:
        sys.exit("no VAE: pass --vae with vae/qwen_image_2.1_vae_bf16.safetensors from unsloth/Qwen-Image-2.1-FP8 "
                 "(the denoiser's README) or an official Qwen-Image-2.1 folder; one next to the denoiser is found by itself")
    (out / "transformer" / "config.json").write_text(json.dumps(dit, indent=1), encoding="utf-8")
    (out / "transformer" / "gguf.json").write_text(json.dumps(
        {"format": "colibri-gguf-v1", "gguf": str(src), "mode": "link", "arch": "qwen_image", "parts": len(parts),
         "size": sum(p.stat().st_size for p in parts)}, indent=1), encoding="utf-8")
    (out / "scheduler" / "scheduler_config.json").write_text(
        json.dumps(QIMG_SCHED_TURBO if variant == "turbo" else QIMG_SCHED, indent=1), encoding="utf-8")
    if variant == "turbo":
        index["sample_sigmas"] = QIMG_TURBO_SIGMAS
    if parts_map:
        index["colibri_parts"] = parts_map
    index["colibri_gguf"] = {"arch": "qwen_image", "mode": "link", "source": str(src), "variant": variant,
                             "name": "Qwen-Image-2.1" + ("-Turbo" if variant == "turbo" else ""),
                             "license": "Qwen Research License: non-commercial use", **notes}
    (out / "model_index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    types = sorted({tensors[n]["type_name"] for n in tensors})
    print(f"colibri model directory ready: {out}  (Qwen-Image-2.1{' Turbo' if variant == 'turbo' else ''}, "
          f"{layers} blocks, {', '.join(types)}, mode link)")
    print(f"  text encoder: {notes['text_encoder']}")
    print(f"  VAE: {notes['vae']}")
    if variant == "turbo":
        print("  Turbo: its 8-step schedule at 8 steps (the default); other step counts take the scheduler's linear one")
    elif "turbo" not in src.name.lower() and args.variant == "auto":
        print("  the base model's schedule (a Turbo denoiser's file name says turbo; --variant turbo when it does not)")


def model_name(meta):
    """What the file calls the model, {"name": "Qwen3-0.6B", "size": "0.6B"} from general.name
    (else basename and size label), {} without either: the banner and the API id of a model
    no colibri variant names (family_registry.display_for, default_model_id)."""
    name = meta.get("general.name")
    if not isinstance(name, str) or not name.strip():
        name = "-".join(str(meta[k]) for k in ("general.basename", "general.size_label") if meta.get(k))
    if not name.strip():
        return {}
    out = {"name": name.strip()}
    if isinstance(meta.get("general.size_label"), str):
        out["size"] = meta["general.size_label"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", choices=("link", "copy"), default="link")
    ap.add_argument("--mtp", type=Path, default=None,
                    help="qwen4exp: the MTP head's GGUF (mtp-*.gguf), unset one next to the model (its folder, "
                         "the parent, an MTP/ folder in either; shared-Q8_0 first); deepseek41: the DSpark head's "
                         "(dspark-*.gguf, arch dflash), which drafts only when named")
    ap.add_argument("--no-mtp", action="store_true", help="qwen4exp, deepseek41: no draft head, plain decoding")
    ap.add_argument("--engram", type=Path, default=None,
                    help="deepseek41: the engram table's own GGUF (engram-*.gguf, per_layer_token_embd) for a model "
                         "GGUF without it, unset one next to the model (its folder, then the parent)")
    ap.add_argument("--mmproj", type=Path, default=None,
                    help="lfm3, mistral-large4, inkling2, qwen4exp, qwen4moe: the vision tower's GGUF (mmproj-*.gguf), unset one next to the model (its folder, "
                         "then the parent; BF16 and F16 first)")
    ap.add_argument("--no-mmproj", action="store_true", help="lfm3, mistral-large4, inkling2, qwen4exp, qwen4moe: text only, no vision tower linked")
    ap.add_argument("--text-encoder", type=Path, default=None,
                    help="Qwen-Image: the text encoder, a Qwen3-VL-8B-Instruct GGUF or an official Qwen-Image-2.1 folder; "
                         "unset, a Qwen3-VL-8B GGUF next to the denoiser (its folder, then the parent; UD-Q4_K_XL first)")
    ap.add_argument("--vae", type=Path, default=None,
                    help="Qwen-Image: the VAE, qwen_image_2.1_vae_bf16.safetensors (unsloth/Qwen-Image-2.1-FP8) or an "
                         "official Qwen-Image-2.1 folder; unset, one next to the denoiser")
    ap.add_argument("--variant", choices=("auto", "base", "turbo"), default="auto",
                    help="Qwen-Image: the denoiser's schedule; auto reads the file name (turbo: Qwen-Image-2.1-Turbo's 8 steps)")
    ap.add_argument("--indexer-compress-ratio", type=int, default=0,
                    help="qwen4exp: when the GGUF's attention.compress_ratios are all 0 (a converter "
                         "that read the layers as qwen_sparse_attention)")
    args = ap.parse_args()
    src = args.gguf.resolve()
    # GGUF_CHECK=1: the file is a header fetched by tools/gguf_header.py, the folder is for the
    # engine's check of it (no tensor is read)
    parts, readers, meta, tensors = open_model(src, header_only=bool(os.environ.get("GGUF_CHECK")))
    arch = meta.get("general.architecture")
    if arch in (None, "qwen_image") and qwen_image_blocks(tensors):
        for r in readers:
            r.close()
        args.out = args.out.resolve()
        return import_qwen_image(args, src, parts, tensors)
    if arch == "qwen3vl":
        sys.exit("qwen3vl: Qwen3-VL's language model is read here as Qwen-Image-2.1's text encoder: import the "
                 "Qwen-Image denoiser GGUF with --text-encoder pointing at this file")
    if arch not in ARCHES:
        sys.exit(f"architecture {arch!r} is not supported yet (supported: {', '.join(ARCHES)})")
    if args.mode == "copy" and arch in COPY_UNREAD:
        sys.exit(f"--mode copy: the {arch} engine reads its GGUF in place only; --mode link (lossless, no copy) is the way")
    cfg, layers = ARCHES[arch](meta, tensors, {"indexer_compress_ratio": args.indexer_compress_ratio,
                                               "readers": None if os.environ.get("GGUF_CHECK") else readers})
    mtp_file, mtp_where = None, None
    if arch in ("qwen4exp", "qwen4moe", "qwen35", "qwen35moe") and not args.no_mtp:
        if f"blk.{layers}.nextn.eh_proj.weight" in tensors:
            mtp_where = "in the model's GGUF"
        else:
            for cand in ([args.mtp] if args.mtp else mtp_candidates(src)):
                why = mtp_head_ok(cand, meta, layers)
                if not why:
                    mtp_file = cand.resolve(); mtp_where = str(mtp_file); break
                if args.mtp:
                    sys.exit(f"--mtp {cand}: {why}")
                print(f"  {cand.name}: not this model's MTP head ({why})")
        if mtp_where and arch in ("qwen4exp", "qwen4moe"):   # the head drafts; the engine reads the rest of it from the GGUF
            cfg["mtp_num_hidden_layers"] = 1
            cfg["mtp"] = {"layer_types": ["full_attention"], "rope_theta": cfg["rope_parameters"]["rope_theta"]}
            cfg["mtp_use_dedicated_embeddings"] = False
    # NemoChonk's MTP head ships as its own GGUF (mtp-*.gguf, blk.<layers> with nextn.*): one next to the model is
    # linked, the engine drafts with it when asked (NC_MTP=1)
    if arch == "nemochonk" and not args.no_mtp:
        for cand in ([args.mtp] if args.mtp else mtp_candidates(src)):
            why = mtp_head_ok(cand, meta, layers)
            if not why:
                mtp_file = cand.resolve(); mtp_where = str(mtp_file); break
            if args.mtp:
                sys.exit(f"--mtp {cand}: {why}")
            print(f"  {cand.name}: not this model's MTP head ({why})")
    # MiMo's MTP layers ship as their own GGUF (mtp-*.gguf, blk.<layers>.. with nextn.*): one next to
    # the model is linked, the engine drafts with it on the CUDA chain (mimo.c, MIMO_MTP=0: not)
    if arch == "mimo2" and not args.no_mtp:
        for cand in ([args.mtp] if args.mtp else mtp_candidates(src)):
            n, why = mimo_mtp_layers(cand, meta, layers)
            if n:
                mtp_file = cand.resolve(); mtp_where = f"{mtp_file} ({n} layers)"
                cfg["num_nextn_predict_layers"] = n
                break
            if args.mtp:
                sys.exit(f"--mtp {cand}: {why}")
            print(f"  {cand.name}: not this model's MTP layers ({why})")
    # DeepSeek V4.1's DSpark head drafts only when --mtp names it: on UD-IQ1_S with the Q8_0
    # head (an RTX PRO 4000, 62 GB of RAM) 22-33% of the drafts were accepted and decode
    # went from 5.0-5.3 tok/s to 4.3-4.6 (docs/gguf.md). A head next to the model is named.
    dspark_file = None
    if arch == "deepseek41" and not args.no_mtp and not any(n.startswith("mtp.") for n in tensors):
        text = cfg.get("text_config", cfg)
        if args.mtp:
            keys, why = dspark_head(args.mtp, meta)
            if not keys:
                sys.exit(f"--mtp {args.mtp}: {why}")
            dspark_file = args.mtp.resolve(); mtp_where = str(dspark_file)
            text.update(keys)
        else:
            mtp_where = next((f"none linked; {c} is this model's, --mtp links it (measured slower on "
                              f"UD-IQ1_S, docs/gguf.md)" for c in dspark_candidates(src) if dspark_head(c, meta)[0]), None)
    tok, tcfg, gen = tokenizer_files(meta)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg["colibri_gguf"] = {"arch": arch, "mode": args.mode, "source": str(src), **model_name(meta)}
    for name, obj in (("config.json", cfg), ("tokenizer.json", tok), ("tokenizer_config.json", tcfg),
                      ("generation_config.json", gen)):
        (args.out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1 if name != "tokenizer.json" else None),
                                     encoding="utf-8")
    if arch == "nemochonk":   # the engine reads Mistral's params.json (nemochonk.c's load)
        (args.out / "params.json").write_text(json.dumps(cfg["nemochonk_params"], indent=1), encoding="utf-8")
    if arch == "deepseek41" and (engram := deepseek41_engram(meta, cfg)):
        (args.out / "dsv41_engram.json").write_text(json.dumps(engram), encoding="utf-8")
    if arch == "hy_v4_flash" and (engram := hy_v4_flash_engram(meta, cfg)):
        (args.out / "hy4_engram.json").write_text(json.dumps(engram), encoding="utf-8")
    target = src
    if args.mode == "copy":
        target = args.out / "model.colibri.gguf"
        size = write_packed(parts, readers, meta, tensors, layers, target)
        print(f"  wrote {target} ({size / 1e9:.2f} GB, experts packed one per {ALIGN}-byte-aligned slot)")
    link = {"format": "colibri-gguf-v1", "gguf": str(target) if args.mode == "link" else target.name,
            "mode": args.mode, "arch": arch, "parts": len(parts),
            "size": sum(p.stat().st_size for p in parts) if args.mode == "link" else target.stat().st_size}
    if mtp_file:
        link["mtp"] = str(mtp_file)
    if dspark_file:
        link["dspark"] = str(dspark_file)
    if arch == "deepseek41" and "deepseek41.ple.layers" in meta and "per_layer_token_embd.weight" not in tensors:
        if args.engram:   # the engram's table in a GGUF of its own
            ok, why = deepseek41_engram_of(args.engram, meta)
            if not ok:
                sys.exit(f"--engram {args.engram}: {why}")
            link["engram"] = str(args.engram.resolve())
        else:
            link_to = next((c for c in deepseek41_engram_candidates(src) if deepseek41_engram_of(c, meta)[0]), None)
            if not link_to:
                sys.exit("deepseek41: the model's engram table is in a GGUF of its own (engram-*.gguf): put it next "
                         "to the model or name it with --engram")
            link["engram"] = str(link_to.resolve())
        print(f"  engram table: {link['engram']}")
    if arch in MMPROJ_PROJECTORS and not args.no_mmproj:   # a vision tower of its own file
        if args.mmproj:
            ok, why = mmproj_of(args.mmproj, arch)
            if not ok:
                sys.exit(f"--mmproj {args.mmproj}: {why}")
            link["mmproj"] = str(args.mmproj.resolve())
        else:
            link_to = next((c for c in mmproj_candidates(src) if mmproj_of(c, arch)[0]), None)
            if link_to:
                link["mmproj"] = str(link_to.resolve())
        print(f"  vision tower: {link.get('mmproj', 'none found next to the model (--mmproj names one): text only')}")
        if link.get("mmproj") and MMPROJ_PROJECTORS[arch] == "pixtral":
            write_pixtral_preprocessor(args.out, link["mmproj"])
        if link.get("mmproj") and arch in ("inkling2", "inkling2_loop"):
            write_inkling2_vision_config(args.out, link["mmproj"])
        if link.get("mmproj") and arch in ("qwen4exp", "qwen4moe"):
            why = write_qwen_vision_config(args.out, link["mmproj"], meta)
            if why:   # the text model stands without it
                print(f"  warning: vision tower {link.pop('mmproj')} left out ({why}): text only")
    (args.out / "gguf.json").write_text(json.dumps(link, indent=1), encoding="utf-8")
    for r in readers:
        r.close()
    print(f"colibri model directory ready: {args.out}  ({arch}, {layers} layers, mode {args.mode})")
    if arch in ("qwen4exp", "qwen4moe", "qwen35", "qwen35moe", "deepseek41", "mimo2"):
        head = "DSpark head" if arch == "deepseek41" else "MTP layers" if arch == "mimo2" else "MTP head"
        print(f"  {head}: {mtp_where or ('off (--no-mtp)' if args.no_mtp else 'none found: decoding without drafts (--mtp names one)')}")


if __name__ == "__main__":
    try:
        main()
    except GGUFError as e:
        sys.exit(f"GGUF: {e}")
