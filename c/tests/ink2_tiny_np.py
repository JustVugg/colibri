#!/usr/bin/env python3
"""A tiny random-weight Inkling-2 snapshot written with numpy alone (no torch, no transformers).

tools/make_tiny_inkling2.py builds its fixture and oracle with transformers; this one has no
oracle and only gives the engine a model it can load and step, for the tests that compare the
engine with itself (tests/ink2_cuda_mux_harness.py). Three layers in blocks of two: sliding (a
ring of 16), global, sliding, so a slot's K/V has both a part that follows the context and
one that does not. Head width 128 and d_rel 16 are what the CUDA chain's packed prompt frame
takes; the experts are int4 g64 inside model.safetensors (colibri_experts), eight a layer,
two a token. The tokenizer is a letter a token (a-z), no merges, no end token: a prompt of n
letters is n tokens and a request decodes all the tokens it asked for.

usage: ink2_tiny_np.py <outdir> [--mtp | --dflash]   (and a random drafter: add_mtp, add_dflash)
"""
import json
import os
import struct
import sys

import numpy as np

D, I, L, E, V = 128, 128, 3, 8, 64
H, KV, HD, K, DREL, EXT, WIN = 2, 2, 128, 4, 16, 32, 16
LOCAL = [0, 2]


def write_safetensors(path, tensors):
    header, chunks, off = {}, [], 0
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": {"float32": "F32", "uint8": "U8", "uint16": "BF16"}[arr.dtype.name],   # uint16: bf16 bits
                        "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hbytes = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for c in chunks:
            f.write(c)


def build(out):
    """Write the snapshot to `out`; returns its tensors by name."""
    os.makedirs(out, exist_ok=True)
    cfg = {
        "model_type": "inkling2",
        "eos_token_id": None,
        "colibri_experts": "int4-g64",
        "text_config": {
            "model_type": "inkling2_text", "hidden_size": D, "num_hidden_layers": L,
            "vocab_size": V, "unpadded_vocab_size": V,
            "num_attention_heads": H, "num_key_value_heads": KV, "head_dim": HD,
            "swa_num_attention_heads": H, "swa_num_key_value_heads": KV, "swa_head_dim": HD,
            "sliding_window_size": WIN, "d_rel": DREL, "rel_extent": EXT, "local_layer_ids": LOCAL,
            "log_scaling_n_floor": 8, "log_scaling_alpha": 0.1,
            "sconv_kernel_size": K, "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
            "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 2,
            "n_routed_experts": E, "num_experts_per_tok": 2, "n_shared_experts": 0,
            "intermediate_size": I, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
        },
    }
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    vocab = {"<unk>": 0, "<bos>": 1, "<pad>": 2}
    for i in range(3, V):
        vocab[chr(ord("a") + (i - 3) % 26) + (str((i - 3) // 26) if i >= 29 else "")] = i
    byte_level = {"add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    tok = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
           "pre_tokenizer": dict(type="ByteLevel", **byte_level), "post_processor": None,
           "decoder": dict(type="ByteLevel", **byte_level),
           "model": {"type": "BPE", "vocab": vocab, "merges": []}}
    with open(os.path.join(out, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tok, f)

    rng = np.random.default_rng(12345)

    def f32(*shape, sc=0.05):
        return (rng.standard_normal(shape) * sc).astype(np.float32)

    def ones(*shape):
        return np.ones(shape, dtype=np.float32)

    def nibbles(*shape):
        lo = np.clip(np.round(rng.normal(8.0, 2.0, size=shape)), 0, 15).astype(np.uint8)
        hi = np.clip(np.round(rng.normal(8.0, 2.0, size=shape)), 0, 15).astype(np.uint8)
        return lo | (hi << 4)

    def scales(*shape):
        return np.clip(rng.normal(0.015, 0.003, size=shape), 0.002, 0.08).astype(np.float32)

    t = {
        "model.llm.embed.weight": f32(V, D, sc=0.1),
        "model.llm.norm.weight": ones(D),
        "model.llm.unembed.weight": f32(V, D, sc=0.1),
        "model.llm.attn_res.output_query": f32(D),
    }
    for i in range(L):
        p = f"model.llm.layers.{i}"
        local = i in LOCAL
        if local:
            t[f"{p}.attn_norm.weight"] = ones(D)
            t[f"{p}.attn.k_sconv.weight"] = f32(KV * HD, K)
            t[f"{p}.attn.v_sconv.weight"] = f32(KV * HD, K)
        else:
            for n in "qkv":
                t[f"{p}.{n}_input_norm.weight"] = ones(D)
            for n in "kv":
                t[f"{p}.attn.{n}_sconv.static_w"] = f32(K, KV * HD)
                t[f"{p}.attn.{n}_sconv.weight_proj"] = f32(KV * K, D)
        t[f"{p}.mlp_norm.weight"] = ones(D)
        t[f"{p}.attn.wq_du.weight"] = f32(H * HD, D)
        t[f"{p}.attn.wk_dv.weight"] = f32(KV * HD, D)
        t[f"{p}.attn.wv_dv.weight"] = f32(KV * HD, D)
        t[f"{p}.attn.wr_du.weight"] = f32(H * DREL, D)
        t[f"{p}.attn.wo_ud.weight"] = f32(D, H * HD)
        t[f"{p}.attn.gate_attn.weight"] = f32(H * HD, D)
        t[f"{p}.attn.attn_sink_proj.weight"] = f32(H, D)
        t[f"{p}.attn.q_l2_clip.scale"] = ones(H, HD)
        t[f"{p}.attn.rel_l2_clip.scale"] = ones(H, DREL)
        t[f"{p}.attn.rel_logits_proj.proj"] = f32(DREL, EXT)
        t[f"{p}.attn_sconv.weight"] = f32(D, K)
        t[f"{p}.mlp_sconv.weight"] = f32(D, K)
        t[f"{p}.mlp.gate.weight"] = f32(E, D, sc=0.2)
        t[f"{p}.mlp.gate.bias"] = f32(E, sc=0.05)
        if i > 0:   # a global layer's residual queries are three: q, k and v
            t[f"model.llm.attn_res.attn_queries.{i - 1}"] = f32(D) if local else f32(3, D)
        t[f"model.llm.attn_res.mlp_queries.{i}"] = f32(D)
        t[f"{p}.mlp.experts.gate_up_proj"] = nibbles(E, 2 * I, D // 2)
        t[f"{p}.mlp.experts.gate_up_proj.qs"] = scales(E, 2 * I, D // 64)
        t[f"{p}.mlp.experts.down_proj"] = nibbles(E, D, I // 2)
        t[f"{p}.mlp.experts.down_proj.qs"] = scales(E, D, I // 64)
    write_safetensors(os.path.join(out, "model.safetensors"), t)
    return t


def add_mtp(out):
    """A random drafter beside the snapshot (INK2_MTP): mtp/mtp.safetensors and config.json's mtp_config, the
    shapes of tools/make_tiny_inkling2.py's --mtp. Its drafts are noise: the verify keeps the target's tokens."""
    mc = {"hidden_size": D, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
          "head_dim": 16, "intermediate_size": 96, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
          "local_layer_ids": [0, 2], "sliding_window_size": 8, "block_size": 4, "markov_rank": 8,
          "markov_head_type": "rnn_hidden", "target_layer_ids": [0, 1, 2, L]}
    ML, MH, MKV, mhd, MI, R = 3, 4, 2, 16, 96, 8
    rng = np.random.default_rng(5)
    mat = lambda *shape: (0.2 * rng.standard_normal(shape)).astype(np.float32)
    gain = lambda n: (1.0 + 0.2 * rng.standard_normal(n)).astype(np.float32)
    t = {"fuse_weight": mat(ML + 1, 4), "mask_embed": mat(D), "norm.weight": gain(D),
         "markov_head.markov_w1.weight": mat(V, R), "markov_head.rnn_proj.weight": mat(3 * R, 2 * R + 2 * D),
         "markov_head.rnn_proj.bias": mat(3 * R), "markov_head.hidden_out.weight": mat(D, R),
         "markov_head.hidden_out.bias": mat(D)}
    for i in range(ML):
        q = f"layers.{i}."
        for n in ("dflare_norm", "input_layernorm", "post_attention_layernorm"):
            t[q + n + ".weight"] = gain(D)
        for n in ("q_norm", "k_norm", "k_norm_ctx"):
            t[q + "self_attn." + n + ".weight"] = gain(mhd)
        t[q + "self_attn.q_proj.weight"] = mat(MH * mhd, D)
        for n in ("k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"):
            t[q + "self_attn." + n + ".weight"] = mat(MKV * mhd, D)
        t[q + "self_attn.o_proj.weight"] = mat(D, MH * mhd)
        t[q + "mlp.gate_proj.weight"], t[q + "mlp.up_proj.weight"] = mat(MI, D), mat(MI, D)
        t[q + "mlp.down_proj.weight"] = mat(D, MI)
    os.makedirs(os.path.join(out, "mtp"), exist_ok=True)
    write_safetensors(os.path.join(out, "mtp", "mtp.safetensors"), t)
    with open(os.path.join(out, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["mtp_config"] = mc
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def add_dflash(out):
    """A random DFlash2 drafter (INK2_DFLASH=<out>/dflash): the checkpoint's names, bf16 as it ships, the
    target's width and vocabulary, taps after each layer visit and the last one's. Its drafts are noise
    (the verify keeps the target's tokens). Returns the directory."""
    DL, DH, DKV, dhd, DI, B, G16, R, TOPK, W = 2, 4, 2, 32, 96, 4, 16, 8, 4, 8
    taps = list(range(L + 1))
    rng = np.random.default_rng(7)
    mat = lambda *shape: (0.2 * rng.standard_normal(shape)).astype(np.float32)
    gain = lambda n: (1.0 + 0.2 * rng.standard_normal(n)).astype(np.float32)
    bf16 = lambda a: (np.ascontiguousarray(a, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    t = {"fc.weight": mat(D, len(taps) * D), "hidden_norm.weight": gain(D), "norm.weight": gain(D),
         "candidate_selector.hidden_projection.weight": mat(R, D),
         "candidate_selector.predecessor_codebook": mat(V, R), "candidate_selector.successor_codebook": mat(V, R)}
    for i in range(DL):
        q = f"layers.{i}."
        t[q + "input_layernorm.weight"], t[q + "post_attention_layernorm.weight"] = gain(D), gain(D)
        t[q + "self_attn.q_norm.weight"], t[q + "self_attn.k_norm.weight"] = gain(dhd), gain(dhd)
        t[q + "self_attn.q_proj.weight"] = mat(DH * dhd, D)
        t[q + "self_attn.k_proj.weight"], t[q + "self_attn.v_proj.weight"] = mat(DKV * dhd, D), mat(DKV * dhd, D)
        t[q + "self_attn.o_proj.weight"] = mat(D, DH * dhd)
        t[q + "mlp.gate_proj.weight"], t[q + "mlp.up_proj.weight"] = mat(DI, D), mat(DI, D)
        t[q + "mlp.down_proj.weight"] = mat(D, DI)
        for c in ("attention_conv", "mlp_conv"):
            t[q + c + ".base_kernel"] = mat(2, 2, D)
            t[q + c + ".kernel_projection.weight"] = mat(4 * (D // G16), D)
    d = os.path.join(out, "dflash")
    os.makedirs(d, exist_ok=True)
    write_safetensors(os.path.join(d, "model.safetensors"), {k: bf16(v) for k, v in t.items()})
    cfg = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": D, "num_hidden_layers": DL,
           "num_attention_heads": DH, "num_key_value_heads": DKV, "head_dim": dhd, "intermediate_size": DI,
           "vocab_size": V, "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
           "use_sliding_window": True, "sliding_window": W, "layer_types": ["sliding_attention"] * DL, "is_causal": False,
           "dflash_config": {"block_size": B, "conv_group_size": G16, "conv_kernel_size": 2, "final_logit_softcapping": 30.0,
                             "mask_token_id": V - 1, "selector_rank": R, "selector_softcap_mode": "after_correction",
                             "selector_top_k": TOPK, "target_layer_ids": taps}}
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return d


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in ("--mtp", "--dflash")):
        sys.exit(__doc__)
    build(sys.argv[1])
    if len(sys.argv) == 3:
        (add_mtp if sys.argv[2] == "--mtp" else add_dflash)(sys.argv[1])
    print(f"tiny Inkling-2 (numpy): {L} layers, hidden {D}, {E} experts a layer -> {sys.argv[1]}")
