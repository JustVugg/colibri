"""GGUF -> colibri directory: both modes give the same model, the planner agrees.

A small but complete qwen35moe GGUF is written with gguf-py (every tensor the
engine reads, mixed ggml types as a UD file has them, a byte tokenizer), then
imported with tools/gguf_import.py in link and in copy mode. The engine must
produce the same tokens from the bare file, the link directory and the copy
container, on the float and on the integer path; the planner must see the
same experts in both directories; and in the container every expert slot must
start on a 4 KiB boundary of the file.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:   # the CI's Python tests run without numpy
    raise unittest.SkipTest("numpy not installed: %s" % exc)

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / ("qwen36.exe" if sys.platform == "win32" else "qwen36")
sys.path.insert(0, str(HERE / "tests"))
sys.path.insert(0, str(HERE))
try:
    import gguf
    from gguf.constants import GGMLQuantizationType as QT
    from test_ggml_quants import make_blocks, TYPES
except ImportError:  # pragma: no cover
    gguf = None

H, LAYERS, E, TOPK, I, VOCAB = 256, 4, 8, 2, 256, 300
QH, KVH, HD, KH, VH, KD = 4, 2, 64, 4, 8, 32


def blocks(name, shape, rng, std=0.02):
    """Synthetic blocks of `name` with realistic magnitude (centred)."""
    blck, size, f16 = TYPES[name]
    rows = int(np.prod(shape[:-1])); nb = shape[-1] // blck
    raw = make_blocks(name, rows * nb, rng)
    probe = gguf.quants.dequantize(raw.reshape(-1), QT[name])
    s = float(np.std(probe)) or 1.0
    for off in f16:
        v = np.frombuffer(raw[:, off:off + 2].tobytes(), dtype=np.float16).astype(np.float32) * (std / s)
        raw[:, off:off + 2] = v.astype(np.float16).view(np.uint8).reshape(-1, 2)
    return raw.reshape(*shape[:-1], nb * size)


def hadamard_rotate(rows, signs, block):
    """prism.hadamard's A(x) = H (D x) on every row (the last axis): D the signs, H a normalized
    Sylvester Walsh-Hadamard transform on each block of `block`"""
    h = np.ones((1, 1), np.float64)
    while h.shape[0] < block:
        h = np.block([[h, h], [h, -h]])
    h /= np.sqrt(block)
    x = rows.astype(np.float64) * signs
    x = x.reshape(*x.shape[:-1], -1, block) @ h.T
    return x.reshape(rows.shape).astype(np.float32)


def write_model(path, rng, dense=False, same_gate_up=False, token=None, ollama=False, dn_types=None, mtp=False, mtp_file=None,
                as_f32=False, hd=None, tied=False):
    """dense: llama.cpp's qwen35 (a dense model of the family): an MLP per layer instead of the
    experts, and no output.weight (the head tied to token_embd), as the small checkpoints ship.
    same_gate_up: every layer's expert up in its gate's type (layer 0 IQ2_XXS, the others
    Q4_K), the pairing the Vulkan tier keeps as the file's blocks.
    ollama: the file as Ollama's converter writes it (the blob of qwen3.6:35b): head_count_kv
    an array per layer (0 on the DeltaNet layers), rope.dimension_sections of three, the flags
    ssm.v_head_reordered and rope.mrope_interleaved, the DeltaNet's dt bias named ssm_dt, the
    shared expert's gate as F16 of shape [H, 1], and the MTP head (mtp.*) and the vision tower
    (v.*) in the model's file. The same weights as without.
    dn_types: {layer: (qkv's type, the gate's)} for DeltaNet layers, Q8_0 for both elsewhere: a
    layer of two types is how unsloth's dynamic mixes ship about half of Qwen3.8-27B's.
    mtp (dense): the checkpoint's MTP head as llama.cpp writes it, one more layer (blk.LAYERS) with
    nextn_predict_layers 1: a full-attention layer with its MLP, nextn.eh_proj and the nextn
    norms, in the types unsloth's Qwen3.8-27B files give them (norms stored as 1 + w).
    mtp_file (with mtp): that head in a file of its own instead, as unsloth's Dynamic v3.1 files ship
    it (MTP/mtp-*.gguf: the same architecture, block_count one more and nextn_predict_layers 1, the
    layer's tensors only); the model's file then has neither the layer nor the key. The same
    weights as with the head inside.
    as_f32 (dense): every block tensor written as the float32 its blocks decode to, and output.weight
    on its own (not tied to token_embd), so two files of the same seed hold the same weights exactly.
    hd (with as_f32): {"block": B, "signs": a +-1 vector of width H}: the file as Prism ML's ternary
    Bonsai GGUFs ship, every matrix but the embedding's rows A(row) (hadamard_rotate), the embedding's
    the same, and prism.hadamard.* saying so. The same products as the file without it. With
    "grouped": True, ssm_out's columns go from tiled value heads to grouped ones before the rotation
    and gdn_v_grouped says so, as Ternary-Bonsai-2-27B ships; "no_meta": True leaves the keys out.
    tied (with as_f32): no output.weight, the head tied to token_embd; with hd, prism.hadamard's version 2
    (tied_output), as the small Ternary-Bonsai-2 models ship."""
    arch = "qwen35" if dense else "qwen35moe"
    w = gguf.GGUFWriter(str(path), arch)
    hw = gguf.GGUFWriter(str(mtp_file), arch) if mtp and mtp_file else None
    p = arch + "."
    moe = (("feed_forward_length", I),) if dense else \
        (("expert_count", E), ("expert_used_count", TOPK), ("expert_feed_forward_length", I), ("expert_shared_feed_forward_length", I))
    for wr, inside in ((w, mtp and hw is None), (hw, True)):
        if wr is None:
            continue
        if inside:
            wr.add_uint32(p + "nextn_predict_layers", 1)
        for k, v in (("block_count", LAYERS + (1 if inside else 0)), ("embedding_length", H), ("attention.head_count", QH),
                     *(() if ollama else (("attention.head_count_kv", KVH),)), ("attention.key_length", HD), ("attention.value_length", HD),
                     *moe, ("full_attention_interval", 4),
                     ("rope.dimension_count", HD // 4), ("ssm.conv_kernel", 4), ("ssm.state_size", KD),
                     ("ssm.group_count", KH), ("ssm.time_step_rank", VH), ("ssm.inner_size", VH * KD),
                     ("context_length", 4096)):
            wr.add_uint32(p + k, v)
    if ollama:
        w.add_array(p + "attention.head_count_kv", [KVH if (L + 1) % 4 == 0 else 0 for L in range(LAYERS)])
        w.add_array(p + "rope.dimension_sections", [HD // 16, HD // 16, HD // 8])
        w.add_bool(p + "ssm.v_head_reordered", True); w.add_bool(p + "rope.mrope_interleaved", True)
        w.add_uint32(p + "vision.block_count", 1); w.add_uint32(p + "image_token_id", VOCAB - 2)
    w.add_float32(p + "rope.freq_base", 1e7); w.add_float32(p + "attention.layer_norm_rms_epsilon", 1e-6)
    toks = [f"<0x{b:02X}>" if b < 256 else f"t{b}" for b in range(VOCAB - 3)] + ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    if token:   # token: one of the vocabulary's words in its place (a non-ASCII one, say)
        toks[VOCAB - 4] = token
    w.add_tokenizer_model("gpt2"); w.add_token_list(toks)
    w.add_token_types([1] * (VOCAB - 3) + [3, 3, 3]); w.add_token_merges([])
    w.add_eos_token_id(VOCAB - 1); w.add_bos_token_id(VOCAB - 3)

    def f32(name, shape): w.add_tensor(name, (rng.standard_normal(shape) * 0.02).astype(np.float32))
    rotated = []

    def q(name, shape, t):
        raw = blocks(t, shape, rng)
        if not as_f32:
            w.add_tensor(name, raw, raw_dtype=QT[t])
            return
        a = gguf.quants.dequantize(raw, QT[t]).astype(np.float32).reshape(shape)
        if hd is not None:
            if hd.get("grouped") and name.endswith(".ssm_out.weight"):   # column head k + KH r -> r + (VH // KH) k
                rep, hdim = VH // KH, a.shape[1] // VH
                cols = a.reshape(a.shape[0], rep, KH, hdim)          # [out, r, k, d]: tiled head k + KH r
                a = np.ascontiguousarray(cols.transpose(0, 2, 1, 3)).reshape(a.shape)   # [out, k, r, d]
            a = hadamard_rotate(a, hd["signs"], hd["block"])
            if name != "token_embd.weight":
                rotated.append(name)
        w.add_tensor(name, a)
    q("token_embd.weight", (VOCAB, H), "Q8_0")
    if not dense or (as_f32 and not tied):
        q("output.weight", (VOCAB, H), "Q6_K")
    w.add_tensor("output_norm.weight", np.ones(H, np.float32))
    conv = 2 * KH * KD + VH * KD
    for L in range(LAYERS):
        b = f"blk.{L}."
        w.add_tensor(b + "attn_norm.weight", np.ones(H, np.float32))
        w.add_tensor(b + "post_attention_norm.weight", np.ones(H, np.float32))
        if dense:
            q(b + "ffn_gate.weight", (I, H), "Q4_K"); q(b + "ffn_up.weight", (I, H), "Q4_K")
            q(b + "ffn_down.weight", (H, I), "Q6_K" if L % 2 else "Q5_K")
        else:
            f32(b + "ffn_gate_inp.weight", (E, H))
            sg = (rng.standard_normal((H,)) * 0.02).astype(np.float32)
            if ollama: w.add_tensor(b + "ffn_gate_inp_shexp.weight", sg.astype(np.float16).reshape(1, H))
            else: w.add_tensor(b + "ffn_gate_inp_shexp.weight", sg.astype(np.float16).astype(np.float32))
            q(b + "ffn_gate_shexp.weight", (I, H), "Q8_0"); q(b + "ffn_up_shexp.weight", (I, H), "Q8_0")
            q(b + "ffn_down_shexp.weight", (H, I), "Q8_0")
            q(b + "ffn_gate_exps.weight", (E, I, H), "IQ2_XXS" if L == 0 else "Q4_K")
            q(b + "ffn_up_exps.weight", (E, I, H), "IQ2_XXS" if same_gate_up and L == 0 else "Q4_K")
            q(b + "ffn_down_exps.weight", (E, H, I), "Q6_K" if L % 2 else "Q5_K")
        if (L + 1) % 4 == 0:
            q(b + "attn_q.weight", (QH * HD * 2, H), "Q8_0"); q(b + "attn_k.weight", (KVH * HD, H), "Q8_0")
            q(b + "attn_v.weight", (KVH * HD, H), "Q8_0"); q(b + "attn_output.weight", (H, QH * HD), "Q8_0")
            w.add_tensor(b + "attn_q_norm.weight", np.ones(HD, np.float32)); w.add_tensor(b + "attn_k_norm.weight", np.ones(HD, np.float32))
        else:
            qkv_t, gate_t = (dn_types or {}).get(L, ("Q8_0", "Q8_0"))
            q(b + "attn_qkv.weight", (conv, H), qkv_t); q(b + "attn_gate.weight", (VH * KD, H), gate_t)
            w.add_tensor(b + "ssm_a", -np.exp(rng.standard_normal(VH).astype(np.float32) * 0.1))
            f32(b + "ssm_alpha.weight", (VH, H)); f32(b + "ssm_beta.weight", (VH, H))
            f32(b + "ssm_conv1d.weight", (conv, 4)); w.add_tensor(b + ("ssm_dt" if ollama else "ssm_dt.bias"), np.zeros(VH, np.float32))
            w.add_tensor(b + "ssm_norm.weight", np.ones(KD, np.float32))
            q(b + "ssm_out.weight", (H, VH * KD), "Q8_0")
    if mtp:   # llama.cpp's nextn layer
        b = f"blk.{LAYERS}."
        o = hw or w
        def norm(name, n): o.add_tensor(name, (1 + rng.standard_normal(n) * 0.1).astype(np.float32))
        def qh(name, shape, t): o.add_tensor(name, blocks(t, shape, rng), raw_dtype=QT[t])
        norm(b + "attn_norm.weight", H); norm(b + "post_attention_norm.weight", H)
        norm(b + "attn_q_norm.weight", HD); norm(b + "attn_k_norm.weight", HD)
        qh(b + "attn_q.weight", (QH * HD * 2, H), "Q6_K"); qh(b + "attn_k.weight", (KVH * HD, H), "Q8_0")
        qh(b + "attn_v.weight", (KVH * HD, H), "Q8_0"); qh(b + "attn_output.weight", (H, QH * HD), "Q6_K")
        qh(b + "ffn_gate.weight", (I, H), "Q6_K"); qh(b + "ffn_up.weight", (I, H), "Q6_K"); qh(b + "ffn_down.weight", (H, I), "Q6_K")
        qh(b + "nextn.eh_proj.weight", (H, 2 * H), "Q6_K")
        norm(b + "nextn.enorm.weight", H); norm(b + "nextn.hnorm.weight", H); norm(b + "nextn.shared_head_norm.weight", H)
        if hw is not None:
            hw.write_header_to_file(); hw.write_kv_data_to_file(); hw.write_tensors_to_file(); hw.close()
    if ollama:   # the MTP head and the vision tower, in the model's file
        f32("mtp.fc.weight", (H, 2 * H)); f32("mtp.layers.0.attn_norm.weight", (H,)); f32("mtp.layers.0.ffn_gate_inp.weight", (E, H))
        f32("v.blk.0.attn_q.weight", (H, H)); f32("v.blk.0.attn_q.bias", (H,)); f32("v.patch_embd.weight", (H, 3, 2, 2))
    if hd is not None and not hd.get("no_meta"):
        w.add_uint32("prism.hadamard.version", 2 if tied else 1); w.add_uint32("prism.hadamard.block_size", hd["block"])
        if tied:
            w.add_bool("prism.hadamard.tied_output", True)
        w.add_string("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
        w.add_string("prism.hadamard.axis", "input-last-dimension"); w.add_string("prism.hadamard.sign_mode", "explicit")
        w.add_array("prism.hadamard.weight_names", rotated); w.add_array("prism.hadamard.sign_widths", [H])
        w.add_array("prism.hadamard.sign_values", [int(v) for v in hd["signs"]])
        w.add_array("prism.hadamard.inverse_weight_names", ["token_embd.weight"])
        w.add_bool("prism.hadamard.gdn_v_grouped", bool(hd.get("grouped")))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def write_mimo2(path, rng, types=None):
    """llama.cpp's mimo2 (MiMo-V2.6), small: a full-attention layer with a dense MLP, then
    sliding-window layers with sinks and routed experts in a GGUF's block types as a K-quant
    file has them (Q4_K gate and up, Q6_K and Q5_K down, IQ2_XXS in one layer), qkv as one
    [Q|K|V], the head Q6_K and the embedding Q8_0 (the mimo engine's GGUF gates). types: a
    tensor's GGUF name -> its type instead."""
    types = types or {}
    w = gguf.GGUFWriter(str(path), "mimo2")
    p = "mimo2."
    layers, h, mi, e, k, heads, hd, vd = 4, 256, 256, 8, 2, 4, 48, 32
    pattern = [0, 1, 1, 1]
    kv = [2 if x == 0 else 4 for x in pattern]
    for key, v in (("block_count", layers), ("embedding_length", h), ("feed_forward_length", 256),
                   ("attention.head_count", heads), ("attention.key_length", hd), ("attention.value_length", vd),
                   ("attention.sliding_window", 8), ("expert_count", e), ("expert_used_count", k),
                   ("expert_feed_forward_length", mi), ("rope.dimension_count", 16), ("context_length", 256)):
        w.add_uint32(p + key, v)
    w.add_array(p + "attention.head_count_kv", kv)
    w.add_array(p + "attention.sliding_window_pattern", pattern)
    w.add_float32(p + "rope.freq_base", 1e7); w.add_float32(p + "rope.freq_base_swa", 1e4)
    w.add_float32(p + "attention.layer_norm_rms_epsilon", 1e-6); w.add_float32(p + "attention.value_scale", 0.707)
    toks = [f"<0x{b:02X}>" if b < 256 else f"t{b}" for b in range(VOCAB - 3)] + ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    w.add_tokenizer_model("gpt2"); w.add_token_list(toks)
    w.add_token_types([1] * (VOCAB - 3) + [3, 3, 3]); w.add_token_merges([])
    w.add_eos_token_id(VOCAB - 1); w.add_bos_token_id(VOCAB - 3)

    def f32(name, shape, std=0.02): w.add_tensor(name, (rng.standard_normal(shape) * std).astype(np.float32))
    def q(name, shape, t):
        t = types.get(name, t)
        if t == "F32": w.add_tensor(name, (rng.standard_normal(shape) * 0.02).astype(np.float32)); return
        w.add_tensor(name, blocks(t, shape, rng), raw_dtype=QT[t])
    q("token_embd.weight", (VOCAB, h), "Q8_0"); q("output.weight", (VOCAB, h), "Q6_K")
    w.add_tensor("output_norm.weight", np.ones(h, np.float32))
    for L in range(layers):
        b = f"blk.{L}."
        w.add_tensor(b + "attn_norm.weight", np.ones(h, np.float32)); w.add_tensor(b + "ffn_norm.weight", np.ones(h, np.float32))
        q(b + "attn_qkv.weight", (heads * hd + kv[L] * (hd + vd), h), "Q4_K" if L % 2 else "Q8_0")
        q(b + "attn_output.weight", (h, heads * vd), "Q8_0")
        if pattern[L]:
            f32(b + "attn_sinks.weight", (heads,), 0.5)
        if L == 0:
            q(b + "ffn_gate.weight", (256, h), "Q4_K"); q(b + "ffn_up.weight", (256, h), "Q4_K")
            q(b + "ffn_down.weight", (h, 256), "Q6_K")
            continue
        f32(b + "ffn_gate_inp.weight", (e, h), 0.5); w.add_tensor(b + "exp_probs_b.bias", np.zeros(e, np.float32))
        gu = "IQ2_XXS" if L == 1 else "Q4_K"
        q(b + "ffn_gate_exps.weight", (e, mi, h), gu); q(b + "ffn_up_exps.weight", (e, mi, h), gu)
        q(b + "ffn_down_exps.weight", (e, h, mi), "Q6_K" if L % 2 else "Q5_K")
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def write_mimo2_mtp(path, rng, layers=4, n=2, h=256, heads=4, kv=4, hd=48, vd=32):
    """MiMo's MTP layers as their own GGUF (the mtp-*.gguf beside a mimo2 model): blk.<layers + j>
    for j < n, each a sliding window's attention with sinks, a dense MLP, nextn.eh_proj over
    [enorm(e) | hnorm(h)] and layer_output_norm, the file's own embedding and head."""
    w = gguf.GGUFWriter(str(path), "mimo2")
    p = "mimo2."
    for key, v in (("block_count", layers + n), ("embedding_length", h), ("nextn_predict_layers", n),
                   ("feed_forward_length", 256), ("attention.head_count", heads)):
        w.add_uint32(p + key, v)
    def q(name, shape, t="Q8_0"): w.add_tensor(name, blocks(t, shape, rng), raw_dtype=QT[t])
    def ones(name): w.add_tensor(name, np.ones(h, np.float32))
    for j in range(n):
        b = f"blk.{layers + j}."
        q(b + "nextn.eh_proj.weight", (h, 2 * h)); ones(b + "nextn.enorm.weight"); ones(b + "nextn.hnorm.weight")
        ones(b + "layer_output_norm.weight"); ones(b + "attn_norm.weight"); ones(b + "ffn_norm.weight")
        q(b + "attn_qkv.weight", (heads * hd + kv * (hd + vd), h)); q(b + "attn_output.weight", (h, heads * vd))
        w.add_tensor(b + "attn_sinks.weight", (rng.standard_normal(heads) * 0.5).astype(np.float32))
        q(b + "ffn_gate.weight", (256, h)); q(b + "ffn_up.weight", (256, h)); q(b + "ffn_down.weight", (h, 256))
    q("token_embd.weight", (VOCAB, h)); q("output.weight", (VOCAB, h)); w.add_tensor("output_norm.weight", np.ones(h, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def write_glmdsa(path, rng, copies=()):
    """llama.cpp's glm-dsa (GLM-5.2), small: a dense first layer, then MoE layers with a shared
    expert; MLA with kv_b split as k_b and v_b in Q8_0 (the colibri engine keeps them as the
    file's blocks), the DSA indexer, experts in Q4_K and IQ2_XXS with Q5_K and Q6_K down, a
    Q4_K and Q8_0 trunk, the head Q6_K and the embedding Q8_0 (colibri's GGUF chain gates).
    copies: the layers whose indexer is the layer before's, byte for byte (unsloth's GLM-5.3
    holds a shared layer's so)."""
    w = gguf.GGUFWriter(str(path), "glm-dsa")
    p = "glm-dsa."
    layers, h, mi, e, k, heads, ql, kvl, nope, rope, vd, ih, idh = 4, 256, 256, 8, 2, 4, 64, 32, 32, 8, 32, 2, 16
    for key, v in (("block_count", layers), ("embedding_length", h), ("feed_forward_length", 256),
                   ("expert_feed_forward_length", mi), ("attention.head_count", heads), ("rope.dimension_count", rope),
                   ("expert_count", e), ("expert_used_count", k), ("expert_shared_count", 1), ("leading_dense_block_count", 1),
                   ("attention.q_lora_rank", ql), ("attention.kv_lora_rank", kvl), ("attention.key_length_mla", nope + rope),
                   ("attention.value_length_mla", vd), ("attention.indexer.top_k", 4096), ("attention.indexer.head_count", ih),
                   ("attention.indexer.key_length", idh), ("context_length", 512)):
        w.add_uint32(p + key, v)
    w.add_float32(p + "rope.freq_base", 1e4); w.add_float32(p + "attention.layer_norm_rms_epsilon", 1e-5)
    w.add_float32(p + "expert_weights_scale", 1.0); w.add_bool(p + "expert_weights_norm", True)
    toks = [f"<0x{b:02X}>" if b < 256 else f"t{b}" for b in range(VOCAB - 3)] + ["<|endoftext|>", "<|user|>", "<|assistant|>"]
    w.add_tokenizer_model("gpt2"); w.add_token_list(toks)
    w.add_token_types([1] * (VOCAB - 3) + [3, 3, 3]); w.add_token_merges([])
    w.add_eos_token_id(VOCAB - 3); w.add_bos_token_id(VOCAB - 2)

    def f32(name, shape, std=0.02): w.add_tensor(name, (rng.standard_normal(shape) * std).astype(np.float32))
    def ones(name, n): w.add_tensor(name, np.ones(n, np.float32))
    def q(name, shape, t): w.add_tensor(name, blocks(t, shape, rng), raw_dtype=QT[t])
    q("token_embd.weight", (VOCAB, h), "Q8_0"); q("output.weight", (VOCAB, h), "Q6_K"); ones("output_norm.weight", h)
    for L in range(layers):
        b = f"blk.{L}."
        ones(b + "attn_norm.weight", h); ones(b + "ffn_norm.weight", h)
        q(b + "attn_q_a.weight", (ql, h), "Q4_K"); ones(b + "attn_q_a_norm.weight", ql)
        q(b + "attn_q_b.weight", (heads * (nope + rope), ql), "Q8_0")
        q(b + "attn_kv_a_mqa.weight", (kvl + rope, h), "Q4_K"); ones(b + "attn_kv_a_norm.weight", kvl)
        q(b + "attn_k_b.weight", (heads * kvl, nope), "Q8_0"); q(b + "attn_v_b.weight", (heads * vd, kvl), "Q8_0")
        q(b + "attn_output.weight", (h, heads * vd), "Q8_0")
        if L not in copies:
            ix = (blocks("Q8_0", (ih * idh, ql), rng), blocks("Q8_0", (idh, h), rng),
                  (rng.standard_normal((ih, h)) * 0.02).astype(np.float32))
        w.add_tensor(b + "indexer.attn_q_b.weight", ix[0], raw_dtype=QT["Q8_0"])
        w.add_tensor(b + "indexer.attn_k.weight", ix[1], raw_dtype=QT["Q8_0"])
        w.add_tensor(b + "indexer.proj.weight", ix[2]); ones(b + "indexer.k_norm.weight", idh)
        w.add_tensor(b + "indexer.k_norm.bias", np.zeros(idh, np.float32))
        if L == 0:
            q(b + "ffn_gate.weight", (256, h), "Q4_K"); q(b + "ffn_up.weight", (256, h), "Q4_K"); q(b + "ffn_down.weight", (h, 256), "Q6_K")
            continue
        f32(b + "ffn_gate_inp.weight", (e, h), 0.5); w.add_tensor(b + "exp_probs_b.bias", np.zeros(e, np.float32))
        q(b + "ffn_gate_shexp.weight", (mi, h), "Q8_0"); q(b + "ffn_up_shexp.weight", (mi, h), "Q8_0")
        q(b + "ffn_down_shexp.weight", (h, mi), "Q8_0")
        gu = "IQ2_XXS" if L == 1 else "Q4_K"
        q(b + "ffn_gate_exps.weight", (e, mi, h), gu); q(b + "ffn_up_exps.weight", (e, mi, h), gu)
        q(b + "ffn_down_exps.weight", (e, h, mi), "Q6_K" if L % 2 else "Q5_K")
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def _engram_exact(rows, ehd):
    """A table both Q8_0 and MXFP8 (ggml type 43) hold exactly, each block's 32 values small integers
    times a power of two: (the Q8_0 rows, the MXFP8 rows) as bytes. Its own generator, so the rest of
    the file draws the same."""
    erng = np.random.default_rng(11)
    nb = ehd // 32
    ints = erng.integers(-15, 16, (rows, nb, 32))
    ex = erng.integers(122, 130, (rows, nb))                      # 2^-5 .. 2^2
    code = {}
    for x in range(256):                                          # E4M3: integers -15 .. 15 exactly
        e, m = (x >> 3) & 15, x & 7
        v = (m / 8 * 2 ** -6) if e == 0 else (1 + m / 8) * 2 ** (e - 7)
        v = -v if x & 0x80 else v
        if v == int(v) and abs(v) <= 15 and int(v) not in code and not (e == 15 and m == 7):
            code[int(v)] = x
    q8 = np.zeros((rows, nb, 34), np.uint8); mx = np.zeros((rows, nb, 33), np.uint8)
    q8[:, :, 0:2] = np.ldexp(1.0, ex - 127).astype(np.float16)[..., None].view(np.uint8)
    q8[:, :, 2:] = ints.astype(np.int8).view(np.uint8)
    mx[:, :, 0] = ex
    mx[:, :, 1:] = np.vectorize(code.get)(ints)
    return q8.reshape(rows, nb * 34), mx.reshape(rows, nb * 33)


def gguf_retype(path, name, ne0, ggml_type):
    """A tensor's first dimension and type rewritten in a written GGUF's header (gguf-py has no type 43:
    its rows go in as I8 of the same bytes)."""
    with open(path, "rb") as f:
        b = bytearray(f.read())
    key = len(name).to_bytes(8, "little") + name.encode()
    at = b.find(key)
    assert at > 0 and b.find(key, at + 1) < 0, name
    o = at + len(key)
    nd = int.from_bytes(b[o:o + 4], "little")
    b[o + 4:o + 12] = int(ne0).to_bytes(8, "little")
    b[o + 4 + 8 * nd:o + 8 + 8 * nd] = int(ggml_type).to_bytes(4, "little")
    with open(path, "wb") as f:
        f.write(bytes(b))


def write_deepseek41(path, rng, engram="IQ4_NL"):
    """A published deepseek41 GGUF (DeepSeek V4.1 Flash), small: no deepseek41.config, the
    config as keys; the compressors (KV sources 1 and 3, a gate where the ratio is 2) and
    the indexer (1, 3 and 4) in BF16; the experts in IQ1_S as the UD-IQ1_S file has them,
    with IQ2_XXS, Q4_K and Q5_K in other layers; the trunk in Q5_K, Q6_K and Q8_0; every
    engram table in one IQ4_NL per_layer_token_embd under global head offsets, and each
    engram layer's gate as one engram_gate (deepseek_v41's GGUF gates).
    engram "Q8_0" or "MXFP8": the table in that type instead, the same values in both
    (_engram_exact); MXFP8 is ggml type 43, as unsloth's UD-IQ3_S and larger files ship it."""
    w = gguf.GGUFWriter(str(path), "deepseek41")
    p = "deepseek41."
    VT = gguf.GGUFValueType
    layers, h, mi, e, k, heads, hd, rope, ql, ol, og = 6, 256, 256, 8, 2, 4, 64, 16, 64, 32, 2
    hc, ih, ihd, ngram, eh, ehd, evocab = 4, 4, 32, 4, 2, 32, 97
    ratios, kv_src, idx_src, eng = [0, 2, 2, 1, 1, 0], [1, 3], [1, 3, 4], [1, 4]
    for key, v in (("block_count", layers), ("context_length", 4096), ("embedding_length", h),
                   ("attention.head_count", heads), ("attention.head_count_kv", 1), ("expert_count", e),
                   ("expert_used_count", k), ("expert_gating_func", 4), ("attention.key_length", hd),
                   ("attention.value_length", hd), ("rope.dimension_count", rope), ("attention.q_lora_rank", ql),
                   ("attention.sliding_window", 8), ("expert_feed_forward_length", mi), ("expert_shared_count", 1),
                   ("attention.indexer.head_count", ih), ("attention.indexer.key_length", ihd),
                   ("attention.indexer.top_k", 4), ("attention.output_group_count", og),
                   ("attention.output_lora_rank", ol), ("hyper_connection.count", hc),
                   ("hyper_connection.sinkhorn_iterations", 20), ("attention.indexer.candidate_source_layer", 3),
                   ("attention.indexer.candidate_top_k_blocks", 2), ("attention.indexer.candidate_block_size", 2),
                   ("rope.scaling.original_context_length", 32), ("ple.ngram_size", ngram),
                   ("ple.heads_per_ngram", eh), ("embedding_length_per_layer_input", ehd),
                   ("engram.vocab_size", evocab), ("engram.pad_token_id", 2), ("engram.compressed_vocab_size", 64)):
        w.add_uint32(p + key, v)
    for key, v in (("rope.freq_base", 10000.0), ("rope.scaling.factor", 16.0), ("attention.layer_norm_rms_epsilon", 1e-20),
                   ("expert_weights_scale", 1.5), ("attention.compress_rope_freq_base", 40000.0),
                   ("hyper_connection.epsilon", 1e-6), ("rope.scaling.yarn_beta_fast", 32.0),
                   ("rope.scaling.yarn_beta_slow", 1.0)):
        w.add_float32(p + key, v)
    w.add_string(p + "rope.scaling.type", "yarn"); w.add_bool(p + "expert_weights_norm", True)
    w.add_array(p + "swiglu_clamp_exp", [10.0] * layers); w.add_array(p + "swiglu_clamp_shexp", [10.0] * layers)
    w.add_array(p + "attention.compress_ratios", ratios); w.add_array(p + "attention.kv_source_layers", kv_src)
    w.add_array(p + "attention.indexer.source_layers", idx_src); w.add_array(p + "ple.layers", eng)
    for key, v in (("dspark.block_size", 3), ("dspark.noise_token_id", 7), ("dspark.markov_rank", 32),
                   ("dspark.expert_count", 4), ("dspark.expert_used_count", 2)):   # write_dflash's head
        w.add_uint32(p + key, v)
    w.add_array(p + "dspark.target_layers", [3, 4, 5])
    # The engram: per layer, (ngram - 1) * heads buckets of distinct primes above the
    # engram vocabulary, their offsets running over every layer's (one tensor holds all),
    # and a layer's ngram odd hash multipliers, past 32 bits as the file's are.
    primes, c = [], evocab - 1
    while len(primes) < len(eng) * (ngram - 1) * eh:
        c += 1
        if all(c % d for d in range(2, int(c ** 0.5) + 1)):
            primes.append(c)
    offsets = [sum(primes[:i]) for i in range(len(primes))]
    mult = [int(x) * 2 + 1 for x in rng.integers(1 << 40, 1 << 50, size=len(eng) * ngram)]
    w.add_key_value(p + "ple.head_vocab_sizes", primes, VT.ARRAY, sub_type=VT.UINT32)
    w.add_key_value(p + "ple.head_offsets", offsets, VT.ARRAY, sub_type=VT.UINT64)
    w.add_key_value(p + "ple.layer_multipliers", mult, VT.ARRAY, sub_type=VT.UINT64)
    w.add_array(p + "engram.token_map", [i % 64 for i in range(VOCAB)])
    toks = [f"<0x{b:02X}>" if b < 256 else f"t{b}" for b in range(VOCAB - 3)] + ["<|begin_of_sentence|>", "<|end_of_sentence|>", "<|pad|>"]
    w.add_tokenizer_model("gpt2"); w.add_token_list(toks)
    w.add_token_types([1] * (VOCAB - 3) + [3, 3, 3]); w.add_token_merges([])
    w.add_bos_token_id(VOCAB - 3); w.add_eos_token_id(VOCAB - 2)

    def f32(name, shape, std=0.02, base=0.0):
        w.add_tensor(name, (base + rng.standard_normal(shape) * std).astype(np.float32))
    def bf16(name, shape, std=0.02, base=0.0):
        v = (base + rng.standard_normal(shape) * std).astype(np.float32)
        raw = (v.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(*shape[:-1], shape[-1] * 2)
        w.add_tensor(name, raw, raw_dtype=QT.BF16)
    def q(name, shape, t): w.add_tensor(name, blocks(t, shape, rng), raw_dtype=QT[t])
    q("token_embd.weight", (VOCAB, h), "Q8_0"); q("output.weight", (VOCAB, h), "Q6_K")
    w.add_tensor("output_norm.weight", np.ones(h, np.float32))
    if engram == "IQ4_NL":
        q("per_layer_token_embd.weight", (sum(primes), ehd), "IQ4_NL")
    else:
        q8, mx = _engram_exact(sum(primes), ehd)
        if engram == "Q8_0": w.add_tensor("per_layer_token_embd.weight", q8, raw_dtype=QT.Q8_0)
        else: w.add_tensor("per_layer_token_embd.weight", mx.view(np.int8))
    mix = (2 + hc) * hc
    for L in range(layers):
        b = f"blk.{L}."
        f32(b + "attn_norm.weight", (h,), 0.01, 1.0); f32(b + "ffn_norm.weight", (h,), 0.01, 1.0)
        for which in ("attn", "ffn"):
            f32(b + f"hc_{which}_fn.weight", (mix, hc * h), 0.01); f32(b + f"hc_{which}_base.weight", (mix,), 0.1)
            w.add_tensor(b + f"hc_{which}_scale.weight", np.full(3, 0.5, np.float32))
        f32(b + "attn_sinks.weight", (heads,), 0.1)
        q(b + "attn_q_a.weight", (ql, h), "Q5_K" if L % 2 else "Q6_K")
        w.add_tensor(b + "attn_q_a_norm.weight", np.ones(ql, np.float32))
        q(b + "attn_q_b.weight", (heads * hd, ql), "Q8_0")
        q(b + "attn_kv.weight", (hd, h), "Q6_K")
        w.add_tensor(b + "attn_kv_a_norm.weight", np.ones(hd, np.float32))
        q(b + "attn_output_a.weight", (og * ol, heads * hd // og), "Q8_0")
        q(b + "attn_output_b.weight", (h, og * ol), "Q8_0")
        if L in kv_src:
            bf16(b + "attn_compressor_kv.weight", (hd, h))
            w.add_tensor(b + "attn_compressor_norm.weight", np.ones(hd, np.float32))
            if ratios[L] > 1:
                bf16(b + "attn_compressor_gate.weight", (hd, h))
        if L in idx_src:
            bf16(b + "indexer.attn_q_b.weight", (ih * ihd, ql)); bf16(b + "indexer.proj.weight", (ih, h))
            if L in kv_src:
                bf16(b + "indexer.attn_k.weight", (ihd, hd))
                w.add_tensor(b + "indexer.k_norm.weight", np.ones(ihd, np.float32))
        f32(b + "ffn_gate_inp.weight", (e, h), 0.05)
        f32(b + "exp_probs_b.bias", (e,), 0.1); f32(b + "exp_probs_b_vl.bias", (e,), 0.1)
        q(b + "ffn_gate_shexp.weight", (mi, h), "Q6_K" if L % 2 else "Q8_0")
        q(b + "ffn_up_shexp.weight", (mi, h), "Q6_K" if L % 2 else "Q8_0")
        q(b + "ffn_down_shexp.weight", (h, mi), "Q6_K")
        gu = {0: "IQ2_XXS", 5: "Q4_K"}.get(L, "IQ1_S")
        q(b + "ffn_gate_exps.weight", (e, mi, h), gu); q(b + "ffn_up_exps.weight", (e, mi, h), gu)
        q(b + "ffn_down_exps.weight", (e, h, mi), {0: "IQ2_XXS", 5: "Q5_K"}.get(L, "IQ1_S"))
        if L in eng:
            f32(b + "engram_gate.weight", (hc, h), 0.05, 1.0)
            q(b + "engram_kv.weight", (h * (hc + 1), (ngram - 1) * eh * ehd), "Q8_0")
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    if engram == "MXFP8":
        gguf_retype(path, "per_layer_token_embd.weight", ehd, 43)


def write_dflash(path, rng, targets=(3, 4, 5)):
    """write_deepseek41's DSpark head as the published files ship it, a GGUF of its own (arch
    dflash): two stages as blk.<s> under V4.1's layer names, MXFP4 routed experts (4, 2 a
    token) and Q8_0 projections, and beside them fc (the target layers 3, 4 and 5 into the
    width), enc.output_norm, output_norm, conf_proj and the BF16 Markov head (rank 32). The
    experts' e8m0 scales are 2^-7 to 2^-4 (make_blocks draws any byte, 2^127 among them)."""
    w = gguf.GGUFWriter(str(path), "dflash")
    p = "dflash."
    stages, h, mi, e, k, heads, hd, ql, ol, og, hc, rank = 2, 256, 256, 4, 2, 4, 64, 64, 32, 2, 4, 32
    for key, v in (("block_count", stages), ("context_length", 4096), ("embedding_length", h),
                   ("feed_forward_length", mi), ("attention.head_count", heads), ("attention.head_count_kv", 1),
                   ("attention.key_length", hd), ("attention.value_length", hd), ("rope.dimension_count", 16),
                   ("attention.q_lora_rank", ql), ("attention.sliding_window", 8), ("expert_count", e),
                   ("expert_used_count", k), ("expert_feed_forward_length", mi), ("expert_shared_count", 1),
                   ("expert_gating_func", 4), ("attention.output_group_count", og), ("attention.output_lora_rank", ol),
                   ("hyper_connection.count", hc), ("hyper_connection.sinkhorn_iterations", 20), ("block_size", 3)):
        w.add_uint32(p + key, v)
    w.add_array(p + "target_layers", list(targets)); w.add_array(p + "attention.compress_ratios", [0] * stages)

    def f32(name, shape, std=0.02, base=0.0):
        w.add_tensor(name, (base + rng.standard_normal(shape) * std).astype(np.float32))
    def bf16(name, shape, std=0.05):
        v = (rng.standard_normal(shape) * std).astype(np.float32)
        w.add_tensor(name, (v.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(*shape[:-1], shape[-1] * 2),
                     raw_dtype=QT.BF16)
    def q(name, shape, t):
        if t == "MXFP4":   # each block's e8m0 byte first, then its 16 bytes of codes
            rows, nb = int(np.prod(shape[:-1])), shape[-1] // 32
            raw = make_blocks("MXFP4", rows * nb, rng)
            raw[:, 0] = rng.integers(120, 124, size=rows * nb, dtype=np.uint8)
            raw = raw.reshape(*shape[:-1], nb * 17)
        else:
            raw = blocks(t, shape, rng)
        w.add_tensor(name, raw, raw_dtype=QT[t])
    mix = (2 + hc) * hc
    for S in range(stages):
        b = f"blk.{S}."
        f32(b + "attn_norm.weight", (h,), 0.01, 1.0); f32(b + "ffn_norm.weight", (h,), 0.01, 1.0)
        for which in ("attn", "ffn"):
            f32(b + f"hc_{which}_fn.weight", (mix, hc * h), 0.01); f32(b + f"hc_{which}_base.weight", (mix,), 0.1)
            w.add_tensor(b + f"hc_{which}_scale.weight", np.full(3, 0.5, np.float32))
        f32(b + "attn_sinks.weight", (heads,), 0.1)
        q(b + "attn_q_a.weight", (ql, h), "Q8_0"); w.add_tensor(b + "attn_q_a_norm.weight", np.ones(ql, np.float32))
        q(b + "attn_q_b.weight", (heads * hd, ql), "Q8_0")
        q(b + "attn_kv.weight", (hd, h), "Q8_0"); w.add_tensor(b + "attn_kv_a_norm.weight", np.ones(hd, np.float32))
        q(b + "attn_output_a.weight", (og * ol, heads * hd // og), "Q8_0"); q(b + "attn_output_b.weight", (h, og * ol), "Q8_0")
        f32(b + "ffn_gate_inp.weight", (e, h), 0.05); f32(b + "exp_probs_b.bias", (e,), 0.1)
        q(b + "ffn_gate_shexp.weight", (mi, h), "Q8_0"); q(b + "ffn_up_shexp.weight", (mi, h), "Q8_0")
        q(b + "ffn_down_shexp.weight", (h, mi), "Q8_0")
        q(b + "ffn_gate_exps.weight", (e, mi, h), "MXFP4"); q(b + "ffn_up_exps.weight", (e, mi, h), "MXFP4")
        q(b + "ffn_down_exps.weight", (e, h, mi), "MXFP4")
    q("fc.weight", (h, len(targets) * h), "Q8_0")
    w.add_tensor("enc.output_norm.weight", np.ones(h, np.float32)); w.add_tensor("output_norm.weight", np.ones(h, np.float32))
    f32("conf_proj.weight", (1, h + rank), 0.05)
    bf16("markov_w1.weight", (VOCAB, rank)); bf16("markov_w2.weight", (VOCAB, rank))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def write_kimik3(path, rng):
    """A published kimi-k3 GGUF (Kimi K3), small: five layers, the first dense, the fourth MLA
    and the rest KDA (head_count_kv 1 and 0); the routed experts in the latent between
    ffn_routed_up and ffn_routed_down, IQ1_S and IQ2_XXS with IQ1_S down as UD-IQ1_S has
    them, a Q6_K and Q8_0 trunk; res_score (res_norm * res_proj), ssm_a (-exp(A_log)) and
    MLA's kv_b split per head into k_b (transposed) and v_b, as the file has them."""
    w = gguf.GGUFWriter(str(path), "kimi-k3")
    p = "kimi-k3."
    layers, h, lat, mi, e, k, heads, kdh, dense = 5, 256, 256, 256, 8, 2, 2, 128, 512
    ql, kvl, nope, rope, vh = 64, 64, 32, 16, 32
    kv = [0, 0, 0, 1, 0]
    P = heads * kdh
    for key, v in (("block_count", layers), ("context_length", 4096), ("embedding_length", h),
                   ("feed_forward_length", dense), ("attention.head_count", heads), ("expert_count", e),
                   ("expert_used_count", k), ("expert_group_used_count", 1), ("expert_gating_func", 2),
                   ("attention.key_length", kvl + rope), ("attention.value_length", kvl), ("ssm.conv_kernel", 4),
                   ("kda.head_dim", kdh), ("attention.q_lora_rank", ql), ("attention.kv_lora_rank", kvl),
                   ("rope.dimension_count", rope), ("attention.key_length_mla", nope + rope),
                   ("attention.value_length_mla", vh), ("expert_feed_forward_length", mi), ("expert_shared_count", 1),
                   ("leading_dense_block_count", 1), ("expert_latent_length", lat), ("attn_res.block_size", 2)):
        w.add_uint32(p + key, v)
    w.add_array(p + "attention.head_count_kv", kv)
    for key, v in (("rope.freq_base", 10000.0), ("attention.layer_norm_rms_epsilon", 1e-5), ("expert_weights_scale", 1.0),
                   ("kda.gate_lower_bound", -5.0), ("activation.situ_beta", 4.0), ("activation.situ_linear_beta", 25.0)):
        w.add_float32(p + key, v)
    w.add_bool(p + "expert_weights_norm", True)
    toks = [f"<0x{b:02X}>" if b < 256 else f"t{b}" for b in range(VOCAB - 3)] + ["[BOS]", "[EOS]", "[PAD]"]
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("kimi-k2"); w.add_token_list(toks)
    w.add_token_types([1] * (VOCAB - 3) + [3, 3, 3]); w.add_token_merges([])
    w.add_bos_token_id(VOCAB - 3); w.add_eos_token_id(VOCAB - 2)

    def f32(name, shape, std=0.02, base=0.0):
        w.add_tensor(name, (base + rng.standard_normal(shape) * std).astype(np.float32))
    def q(name, shape, t): w.add_tensor(name, blocks(t, shape, rng), raw_dtype=QT[t])
    q("token_embd.weight", (VOCAB, h), "Q8_0"); q("output.weight", (VOCAB, h), "Q6_K")
    w.add_tensor("output_norm.weight", np.ones(h, np.float32)); f32("output_res_score.weight", (h,), 0.05)
    for L in range(layers):
        b = f"blk.{L}."
        f32(b + "attn_norm.weight", (h,), 0.01, 1.0); f32(b + "ffn_norm.weight", (h,), 0.01, 1.0)
        f32(b + "attn_res_score.weight", (h,), 0.05); f32(b + "ffn_res_score.weight", (h,), 0.05)
        if kv[L] == 0:   # KDA
            q(b + "attn_q.weight", (P, h), "Q6_K"); q(b + "attn_k.weight", (P, h), "Q6_K")
            q(b + "attn_v.weight", (P, h), "Q6_K"); q(b + "ssm_g.weight", (P, h), "Q6_K")
            q(b + "attn_output.weight", (h, P), "Q6_K")
            for c3 in "qkv":
                f32(b + f"ssm_conv1d_{c3}.weight", (P, 1, 4), 0.2)
            q(b + "ssm_f_a.weight", (kdh, h), "Q6_K"); q(b + "ssm_f_b.weight", (P, kdh), "Q8_0")
            f32(b + "ssm_beta.weight", (heads, h), 0.05); f32(b + "ssm_dt.bias", (P,), 0.1)
            w.add_tensor(b + "ssm_norm.weight", np.ones(kdh, np.float32))
            w.add_tensor(b + "ssm_a", -np.exp(rng.standard_normal(heads).astype(np.float32) * 0.3))
        else:            # MLA
            q(b + "attn_q_a.weight", (ql, h), "Q6_K"); w.add_tensor(b + "attn_q_a_norm.weight", np.ones(ql, np.float32))
            q(b + "attn_q_b.weight", (heads * (nope + rope), ql), "Q8_0")
            q(b + "attn_kv_a_mqa.weight", (kvl + rope, h), "Q6_K"); w.add_tensor(b + "attn_kv_a_norm.weight", np.ones(kvl, np.float32))
            q(b + "attn_k_b.weight", (heads, kvl, nope), "Q8_0"); q(b + "attn_v_b.weight", (heads, vh, kvl), "Q8_0")
            q(b + "attn_output.weight", (h, heads * vh), "Q8_0"); q(b + "attn_gate.weight", (heads * vh, h), "Q6_K")
        if L == 0:
            q(b + "ffn_gate.weight", (dense, h), "Q6_K"); q(b + "ffn_up.weight", (dense, h), "Q6_K")
            q(b + "ffn_down.weight", (h, dense), "Q6_K")
            continue
        f32(b + "ffn_gate_inp.weight", (e, h), 0.05); f32(b + "exp_probs_b.bias", (e,), 0.1)
        w.add_tensor(b + "ffn_routed_norm.weight", np.ones(lat, np.float32))
        q(b + "ffn_routed_down.weight", (lat, h), "Q6_K"); q(b + "ffn_routed_up.weight", (h, lat), "Q6_K")
        q(b + "ffn_gate_shexp.weight", (mi, h), "Q6_K"); q(b + "ffn_up_shexp.weight", (mi, h), "Q6_K")
        q(b + "ffn_down_shexp.weight", (h, mi), "Q6_K")
        gu = "IQ2_XXS" if L == 1 else "IQ1_S"
        q(b + "ffn_gate_exps.weight", (e, mi, lat), gu); q(b + "ffn_up_exps.weight", (e, mi, lat), gu)
        q(b + "ffn_down_exps.weight", (e, lat, mi), "IQ1_S")
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def engine_tokens(snap, ref, env=None):
    p = subprocess.run([str(ENGINE), "2", "8", str(ref)], env=dict(os.environ, SNAP=str(snap), OMP_NUM_THREADS="2",
                       COLI_NO_OMP_TUNE="1", **(env or {})), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.stdout.decode("utf-8", "replace")
    line = [l for l in out.splitlines() if l.startswith("C engine")]
    if not line:
        raise AssertionError(f"engine produced no tokens (rc {p.returncode}):\n{out[-2000:]}")
    return line[-1].split(":", 1)[1].split("Text")[0].split()


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
@unittest.skipUnless(ENGINE.is_file(), "qwen36 is not built")
class GgufImport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); d = Path(cls.tmp.name)
        cls.src = d / "tiny-qwen35moe.gguf"
        write_model(cls.src, np.random.default_rng(11))
        cls.ref = d / "ref.json"
        cls.ref.write_text(json.dumps({"prompt_ids": [5, 6, 7, 8], "full_ids": [5, 6, 7, 8] + [0] * 12}))
        for mode in ("link", "copy"):
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(cls.src), str(d / mode), "--mode", mode],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert p.returncode == 0, p.stdout.decode()
        cls.dir = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_directories_are_complete(self):
        for mode in ("link", "copy"):
            d = self.dir / mode
            for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "gguf.json"):
                self.assertTrue((d / f).is_file(), f"{mode}: {f}")
            cfg = json.loads((d / "config.json").read_text())
            self.assertEqual(cfg["model_type"], "qwen3_5_moe_text")
            self.assertEqual((cfg["num_hidden_layers"], cfg["num_experts"], cfg["hidden_size"]), (LAYERS, E, H))
            self.assertEqual(cfg["layer_types"][3], "full_attention")
            tok = json.loads((d / "tokenizer.json").read_text())
            self.assertNotIn("<|im_end|>", tok["model"]["vocab"])          # added tokens live in added_tokens only
            self.assertTrue(any(a["content"] == "<|im_end|>" and a["special"] for a in tok["added_tokens"]))
        self.assertTrue((self.dir / "copy" / "model.colibri.gguf").is_file())
        self.assertFalse((self.dir / "link" / "model.colibri.gguf").exists())

    def test_import_writes_utf8_whatever_the_locale(self):
        """#2189: Path.write_text took the locale's code page (cp1252 on that Windows box) and
        the byte tokenizer's characters (U+0100 and up) stopped the import; a child Python whose
        locale is ASCII (no UTF-8 mode, no locale coercion) must write the same files."""
        src = self.dir / "tiny-non-ascii.gguf"
        write_model(src, np.random.default_rng(11), token="\u0120caf\u00e9\u0100")
        env = {**os.environ, "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0", "LC_ALL": "C", "LANG": "C"}
        env.pop("PYTHONIOENCODING", None)
        dirs = {}
        for label, e in (("utf8", {**os.environ, "PYTHONUTF8": "1"}), ("ascii", env)):
            dirs[label] = self.dir / f"link-{label}"
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(src), str(dirs[label]), "--mode", "link"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e)
            self.assertEqual(p.returncode, 0, f"{label}: " + p.stdout.decode("utf-8", "replace")[-2000:])
        for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "gguf.json"):
            self.assertEqual((dirs["ascii"] / f).read_bytes(), (dirs["utf8"] / f).read_bytes(), f)
        tok = json.loads((dirs["ascii"] / "tokenizer.json").read_text(encoding="utf-8"))
        self.assertIn("\u0120caf\u00e9\u0100", tok["model"]["vocab"])

    def test_same_tokens_from_file_link_and_copy(self):
        for env in ({}, {"GQ_EXACT": "1"}):
            with self.subTest(path="exact" if env else "integer"):
                a = engine_tokens(self.src, self.ref, env)
                self.assertEqual(engine_tokens(self.dir / "link", self.ref, env), a)
                self.assertEqual(engine_tokens(self.dir / "copy", self.ref, env), a)

    def test_header_check(self):
        """GGUF_CHECK=1 checks every tensor the loader wants without reading one: it used to
        crash on the final norm, whose 1 it took off a weight it had not read."""
        p = subprocess.run([str(ENGINE), "2", "8", str(self.ref)], env=dict(os.environ, SNAP=str(self.src), GGUF_CHECK="1",
                           OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = p.stdout.decode("utf-8", "replace")
        self.assertEqual(p.returncode, 0, out[-2000:])
        self.assertIn("GGUF CHECK OK", out)

    def test_container_slots_are_4k_aligned(self):
        r = gguf.GGUFReader(str(self.dir / "copy" / "model.colibri.gguf"))
        self.assertEqual(r.fields["colibri.layout"].contents(), "expert-packed-v1")
        packed = [t for t in r.tensors if t.name.endswith("ffn_exps_colibri")]
        self.assertEqual(len(packed), LAYERS)
        for t in packed:
            self.assertEqual(t.data_offset % 4096, 0, t.name)
            self.assertEqual(int(t.shape[0]) % 4096, 0, t.name)      # slot stride
        # each matrix's [cols, rows], which the engines reading through st_gguf.h need
        dims = [int(x) for x in r.fields["colibri.expert_dims"].contents()]
        self.assertEqual(dims, [H, I, H, I, I, H] * LAYERS)
        # the dense tensors are the source's, byte for byte
        src = gguf.GGUFReader(str(self.src))
        s = {t.name: t for t in src.tensors}
        for t in r.tensors:
            if t.name in s:
                self.assertTrue(np.array_equal(np.array(t.data).view(np.uint8), np.array(s[t.name].data).view(np.uint8)), t.name)

    def test_planner_sees_the_same_experts(self):
        import resource_plan as rp
        a, b = rp.analyze_model(str(self.dir / "link")), rp.analyze_model(str(self.dir / "copy"))
        for k in ("expert_count", "expert_layers", "expert_bytes", "per_cap_bytes", "dense_bytes"):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual(a["expert_count"], LAYERS * E)


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
@unittest.skipUnless(ENGINE.is_file(), "qwen36 is not built")
class OllamaQwen35Moe(unittest.TestCase):
    """The blob Ollama pulls for qwen3.6:35b comes from Ollama's converter, not llama.cpp's:
    head_count_kv is an array per layer (0 on the DeltaNet layers), the DeltaNet's dt bias is
    blk.N.ssm_dt, and the MTP head and the vision tower sit in the model's file. The import
    used to stop on the array, and the engine's check refused the file for the tensors it
    would not use; now both give the llama.cpp file's config and tokens."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); d = Path(cls.tmp.name)
        cls.src = {}
        for kind in ("llama", "ollama"):
            cls.src[kind] = d / f"tiny-{kind}.gguf"
            write_model(cls.src[kind], np.random.default_rng(11), ollama=kind == "ollama")
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(cls.src[kind]), str(d / kind), "--mode", "link"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert p.returncode == 0, p.stdout.decode()
        cls.ref = d / "ref.json"
        cls.ref.write_text(json.dumps({"prompt_ids": [5, 6, 7, 8], "full_ids": [5, 6, 7, 8] + [0] * 12}))
        cls.dir = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_same_config(self):
        a = json.loads((self.dir / "llama" / "config.json").read_text())
        b = json.loads((self.dir / "ollama" / "config.json").read_text())
        self.assertEqual(b["num_key_value_heads"], KVH)
        for cfg in (a, b):   # the import's record of its source names the file
            for k in [k for k, v in cfg.items() if isinstance(v, dict) and "source" in v]: cfg.pop(k)
        self.assertEqual(a, b)

    def test_the_check_passes(self):
        p = subprocess.run([str(ENGINE), "2", "8", str(self.ref)], env=dict(os.environ, SNAP=str(self.src["ollama"]), GGUF_CHECK="1",
                           OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = p.stdout.decode("utf-8", "replace")
        self.assertEqual(p.returncode, 0, out[-2000:])
        self.assertIn("GGUF CHECK OK", out)
        self.assertNotIn("not used by the qwen36 engine", out)

    def test_the_same_tokens(self):
        for env in ({}, {"GQ_EXACT": "1"}):
            with self.subTest(path="exact" if env else "integer"):
                a = engine_tokens(self.src["llama"], self.ref, env)
                self.assertEqual(engine_tokens(self.src["ollama"], self.ref, env), a)
                self.assertEqual(engine_tokens(self.dir / "ollama", self.ref, env), a)


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
@unittest.skipUnless(ENGINE.is_file(), "qwen36 is not built")
class GgufImportDense(unittest.TestCase):
    """llama.cpp's qwen35 (the family's dense models): the importer writes a dense config with
    the head tied to the embedding, and the engine gives the same tokens from the bare file
    and from the link directory, on the float and on the integer path."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); d = Path(cls.tmp.name)
        cls.src = d / "tiny-qwen35.gguf"
        write_model(cls.src, np.random.default_rng(12), dense=True)
        cls.ref = d / "ref.json"
        cls.ref.write_text(json.dumps({"prompt_ids": [5, 6, 7, 8], "full_ids": [5, 6, 7, 8] + [0] * 12}))
        p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(cls.src), str(d / "link"), "--mode", "link"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert p.returncode == 0, p.stdout.decode()
        cls.dir = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_dense_config(self):
        cfg = json.loads((self.dir / "link" / "config.json").read_text())
        self.assertEqual(cfg["model_type"], "qwen3_5_text")
        self.assertEqual((cfg["num_hidden_layers"], cfg["hidden_size"], cfg["intermediate_size"]), (LAYERS, H, I))
        self.assertNotIn("num_experts", cfg)
        self.assertTrue(cfg["tie_word_embeddings"])

    def test_same_tokens_from_file_and_link(self):
        for env in ({}, {"GQ_EXACT": "1"}):
            with self.subTest(path="exact" if env else "integer"):
                self.assertEqual(engine_tokens(self.dir / "link", self.ref, env), engine_tokens(self.src, self.ref, env))


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
class ContainerLayers(unittest.TestCase):
    """The container of a model whose first layers are dense (GLM-5.3-Flash, Inkling): those
    layers have no slot and zeros in the layout keys, the others their packed experts; and an
    engine that does not read containers (qwen4exp) is refused before anything is written."""
    def test_dense_layers_get_no_slot(self):
        import tools.gguf_import as gi
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "m.gguf"
            w = gguf.GGUFWriter(str(src), "glm5-next")
            w.add_tensor("blk.0.ffn_gate.weight", blocks("Q8_0", (64, 64), rng), raw_dtype=QT["Q8_0"])
            for k, shape in (("gate", (4, 32, 64)), ("up", (4, 32, 64)), ("down", (4, 64, 32))):
                w.add_tensor(f"blk.1.ffn_{k}_exps.weight", blocks("Q8_0", shape, rng), raw_dtype=QT["Q8_0"])
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            parts, readers, meta, tensors = gi.open_model(src)
            out = Path(d) / "c.gguf"
            gi.write_packed(parts, readers, meta, tensors, 2, out)
            for rd in readers:
                rd.close()
            r = gguf.GGUFReader(str(out))
            self.assertEqual([t.name for t in r.tensors if t.name.endswith("ffn_exps_colibri")], ["blk.1.ffn_exps_colibri"])
            stride = [int(x) for x in r.fields["colibri.expert_stride"].contents()]
            self.assertEqual(stride[0], 0)
            self.assertEqual(stride[1] % 4096, 0)
            self.assertEqual([int(x) for x in r.fields["colibri.expert_dims"].contents()], [0] * 6 + [64, 32, 64, 32, 32, 64])
            self.assertIn("blk.0.ffn_gate.weight", [t.name for t in r.tensors])

    def test_no_container_for_qwen4exp(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "q.gguf"
            w = gguf.GGUFWriter(str(src), "qwen4exp")
            w.add_tensor("token_embd.weight", np.zeros((4, 32), np.float32))
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(src), str(Path(d) / "out"), "--mode", "copy"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("--mode link", p.stdout.decode())
            self.assertFalse((Path(d) / "out").exists())


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
class PlannerExperts(unittest.TestCase):
    """The planner's inventory of a GGUF: one entry per routed expert under a name every family
    counts (resource_plan._GGUF_EXPERT), and the model's own layers from its config, so that
    a file whose nextn_predict_layers does not count its blocks (antirez's V4) loses none."""
    def test_trailing_unit_dimension(self):
        """llama-quantize can write a fourth dimension of size one on expert stacks."""
        import resource_plan as rp
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "m.gguf"
            w = gguf.GGUFWriter(str(src), "qwen35moe")
            w.add_tensor("blk.0.ffn_up_exps.weight", np.zeros((1, 4, 32, 64), np.float32))
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            tensors = list(rp._gguf_tensor_sizes([src], 1))
            self.assertEqual(len(tensors), 4)
            for i, (name, size, dtype, shape) in enumerate(tensors):
                self.assertEqual(name, f"model.layers.0.mlp.experts.{i}.up_proj.weight")
                self.assertEqual(size, 32 * 64 * 4)
                self.assertEqual(shape, [32, 64])

    def test_layers_from_the_config(self):
        import resource_plan as rp
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "m.gguf"
            w = gguf.GGUFWriter(str(src), "deepseek4")
            w.add_uint32("deepseek4.block_count", 3); w.add_uint32("deepseek4.nextn_predict_layers", 1)
            for L in range(3):
                for k, shape in (("gate", (4, 32, 64)), ("up", (4, 32, 64)), ("down", (4, 64, 32))):
                    w.add_tensor(f"blk.{L}.ffn_{k}_exps.weight", blocks("Q8_0", shape, rng), raw_dtype=QT["Q8_0"])
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            def layers_seen(n):
                return sorted({int(m.group(1)) for name, *_ in rp._gguf_tensor_sizes([src], n)
                               for m in [rp._GGUF_EXPERT.match(name)] if m})
            self.assertEqual(layers_seen(3), [0, 1, 2])
            self.assertEqual(layers_seen(None), [0, 1])   # the file's own count: the last block taken for MTP
            per = [size for name, size, *_ in rp._gguf_tensor_sizes([src], 3) if name.startswith("model.layers.0.mlp.experts.1.")]
            self.assertEqual(sum(per), 3 * 32 * 2 * 34)   # gate, up, down: 32 rows of two Q8_0 blocks each


class Qwen3MoeConfig(unittest.TestCase):
    """llama.cpp's qwen3moe (Qwen3-30B-A3B, Qwen3-Coder) as the qwen36 engine's config, from the
    metadata of unsloth's Qwen3-Coder-30B-A3B-Instruct GGUF: every layer attention, no shared
    expert, the head untied when the file has output.weight."""
    def test_coder_metadata(self):
        import tools.gguf_import as gi
        p = "qwen3moe."
        meta = {p + k: v for k, v in {
            "block_count": 48, "context_length": 262144, "embedding_length": 2048, "feed_forward_length": 5472,
            "attention.head_count": 32, "attention.head_count_kv": 4, "rope.freq_base": 10000000.0,
            "attention.layer_norm_rms_epsilon": 1e-6, "expert_used_count": 8, "attention.key_length": 128,
            "attention.value_length": 128, "expert_count": 128, "expert_feed_forward_length": 768,
            "expert_shared_feed_forward_length": 0}.items()}
        tensors = {"token_embd.weight": {"dims": [2048, 151936]}, "output.weight": {"dims": [2048, 151936]}}
        cfg, layers = gi.qwen3moe_config(meta, tensors)
        self.assertEqual(layers, 48)
        self.assertEqual(cfg["model_type"], "qwen3_moe")
        self.assertEqual((cfg["num_experts"], cfg["num_experts_per_tok"], cfg["moe_intermediate_size"]), (128, 8, 768))
        self.assertEqual((cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]), (32, 4, 128))
        self.assertEqual(cfg["layer_types"], ["full_attention"] * 48)
        self.assertFalse(cfg["tie_word_embeddings"])
        self.assertEqual(cfg["vocab_size"], 151936)


class Qwen3DenseConfig(unittest.TestCase):
    """llama.cpp's qwen3 (the dense Qwen3) as the qwen36 engine's config: Qwen3-0.6B's numbers,
    whose head (128) is not the width over the heads (64), and whose embedding is tied."""
    def test_small_tied(self):
        import tools.gguf_import as gi
        p = "qwen3."
        meta = {p + k: v for k, v in {
            "block_count": 28, "context_length": 40960, "embedding_length": 1024, "feed_forward_length": 3072,
            "attention.head_count": 16, "attention.head_count_kv": 8, "rope.freq_base": 1000000.0,
            "attention.layer_norm_rms_epsilon": 1e-6, "attention.key_length": 128,
            "attention.value_length": 128}.items()}
        tensors = {"token_embd.weight": {"dims": [1024, 151936]}}
        cfg, layers = gi.qwen3_config(meta, tensors)
        self.assertEqual(layers, 28)
        self.assertEqual((cfg["model_type"], cfg["architectures"]), ("qwen3", ["Qwen3ForCausalLM"]))
        self.assertEqual((cfg["intermediate_size"], cfg["head_dim"]), (3072, 128))
        for k in ("num_experts", "num_experts_per_tok", "moe_intermediate_size"):
            self.assertNotIn(k, cfg)
        self.assertEqual(cfg["layer_types"], ["full_attention"] * 28)
        self.assertTrue(cfg["tie_word_embeddings"])
        # the family registry plans it as a dense qwen36 model: KV on every layer, no experts
        from family_registry import family_by_id
        fam = family_by_id("qwen36")
        self.assertIn("qwen3", fam.model_types)

    def test_named_by_the_file(self):
        """A GGUF no variant of the family names keeps its own name (general.name) in the
        banner and the API id, not the family's (it was served as qwen3.6-colibri)."""
        import tools.gguf_import as gi
        from family_registry import resolve_model, display_for, default_model_id
        meta = {"general.name": "Qwen3-0.6B", "general.basename": "Qwen3", "general.size_label": "0.6B"}
        self.assertEqual(gi.model_name(meta), {"name": "Qwen3-0.6B", "size": "0.6B"})
        self.assertEqual(gi.model_name({"general.basename": "Qwen3", "general.size_label": "8B"}), {"name": "Qwen3-8B", "size": "8B"})
        self.assertEqual(gi.model_name({}), {})
        cfg, _ = gi.qwen3_config({"qwen3." + k: v for k, v in {
            "block_count": 28, "embedding_length": 1024, "feed_forward_length": 3072,
            "attention.head_count": 16, "attention.head_count_kv": 8, "attention.key_length": 128}.items()},
            {"token_embd.weight": {"dims": [1024, 151936]}})
        with tempfile.TemporaryDirectory() as d:
            named = dict(cfg, colibri_gguf={"arch": "qwen3", "mode": "link", "source": "x.gguf", **gi.model_name(meta)})
            (Path(d) / "config.json").write_text(json.dumps(named))
            r = resolve_model(d)
            self.assertEqual(display_for(r), ("Qwen3-0.6B", "0.6B"))
            self.assertEqual(default_model_id(r), "qwen3-0.6b-colibri")
            # a GGUF of a model colibri names keeps that name and id (Qwen3-Coder-30B-A3B)
            coder, _ = gi.qwen3moe_config({"qwen3moe." + k: v for k, v in {
                "block_count": 48, "embedding_length": 2048, "attention.head_count": 32, "attention.head_count_kv": 4,
                "attention.key_length": 128, "expert_count": 128, "expert_used_count": 8,
                "expert_feed_forward_length": 768}.items()}, {"token_embd.weight": {"dims": [2048, 151936]}})
            coder["colibri_gguf"] = {"arch": "qwen3moe", "name": "Qwen3-Coder-30B-A3B-Instruct"}
            (Path(d) / "config.json").write_text(json.dumps(coder))
            r = resolve_model(d)
            self.assertEqual(display_for(r), ("Qwen3-Coder-30B-A3B", "30B"))
            self.assertEqual(default_model_id(r), "qwen3-coder-30b-a3b-colibri")


class DeepSeekV4Config(unittest.TestCase):
    """llama.cpp's deepseek4 as the deepseek_v4 engine's config.json, from unsloth's
    DeepSeek-V4-Flash-0731 header numbers; layers counted by the attention blocks (antirez's
    main files say nextn_predict_layers 1 and keep the MTP head apart)."""
    def test_flash_metadata(self):
        import tools.gguf_import as gi
        p = "deepseek4."
        meta = {p + k: v for k, v in {
            "block_count": 43, "context_length": 1048576, "embedding_length": 4096, "attention.head_count": 64,
            "attention.head_count_kv": 1, "attention.key_length": 512, "rope.dimension_count": 64,
            "attention.q_lora_rank": 1024, "attention.output_group_count": 8, "attention.output_lora_rank": 1024,
            "attention.sliding_window": 128, "attention.indexer.head_count": 64, "attention.indexer.key_length": 128,
            "attention.indexer.top_k": 512, "expert_count": 256, "expert_used_count": 6, "expert_shared_count": 1,
            "expert_feed_forward_length": 2048, "hash_layer_count": 3, "hyper_connection.count": 4,
            "hyper_connection.sinkhorn_iterations": 20, "expert_weights_scale": 1.5, "expert_gating_func": 4,
            "attention.compress_ratios": [0, 0] + [4, 128] * 21 + [0], "attention.compress_rope_freq_base": 160000.0,
            "swiglu_clamp_exp": [10.0] * 43, "nextn_predict_layers": 1, "rope.scaling.factor": 16.0,
            "rope.scaling.original_context_length": 65536}.items()}
        tensors = {"token_embd.weight": {"dims": [4096, 129280]}}
        tensors.update({f"blk.{b}.attn_q_a.weight": {} for b in range(43)})
        cfg, layers = gi.deepseek4_config(meta, tensors)
        self.assertEqual(layers, 43)
        self.assertEqual((cfg["model_type"], cfg["scoring_func"], cfg["num_hash_layers"]), ("deepseek_v4", "sqrtsoftplus", 3))
        self.assertEqual((cfg["o_groups"], cfg["q_lora_rank"], cfg["head_dim"]), (8, 1024, 512))
        self.assertEqual(cfg["compress_ratios"][:4], [0, 0, 4, 128])
        self.assertEqual(cfg["num_nextn_predict_layers"], 0)
        self.assertEqual(cfg["rope_scaling"]["original_max_position_embeddings"], 65536)

    def test_pre_tokenizers(self):
        import tools.gguf_import as gi
        ds = gi.pre_tokenizer("joyai-llm")
        self.assertEqual([x["type"] for x in ds["pretokenizers"]], ["Split", "Split", "Split", "ByteLevel"])
        self.assertIn("][A-Za-z]+|", ds["pretokenizers"][2]["pattern"]["Regex"])   # what tok.h keys DeepSeek on
        self.assertIn("\\p{Lu}", gi.pre_tokenizer("inkling")["pretokenizers"][0]["pattern"]["Regex"])   # o200k
        self.assertEqual(gi.pre_tokenizer("qwen2"), {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True})

    def test_qwen4_ignores_merges(self):
        import tools.gguf_import as gi
        meta = {"tokenizer.ggml.pre": "qwen4", "tokenizer.ggml.tokens": ["a", "b", "ab"], "tokenizer.ggml.merges": ["a b"],
                "tokenizer.ggml.token_type": [1, 1, 1]}
        tok, _, _ = gi.tokenizer_files(meta)
        self.assertTrue(tok["model"]["ignore_merges"])   # Qwen4's tokenizer.json sets it; the GGUF does not carry it
        # the official tokenizer-compat/tokenizer.json's: Qwen3.5's split, then the bytes without GPT-2's regex
        pre = tok["pre_tokenizer"]
        self.assertEqual([p["type"] for p in pre["pretokenizers"]], ["Split", "ByteLevel"])
        self.assertEqual(pre["pretokenizers"][0]["pattern"]["Regex"], gi.QWEN4_SPLITS[0])
        self.assertIn(r"[\p{L}\p{M}]+|\p{N}|", gi.QWEN4_SPLITS[0])   # Qwen3.5's: marks with the letters, one digit a piece
        self.assertFalse(pre["pretokenizers"][1]["use_regex"])


class InklingConfig(unittest.TestCase):
    """llama.cpp's inkling as the inkling engine's config.json, from unsloth's Inkling-Small
    header: global layers every sixth, two dense blocks, KV heads from the per-layer array."""
    def test_small_metadata(self):
        import tools.gguf_import as gi
        p = "inkling."
        local = [i % 6 != 5 for i in range(42)]
        meta = {p + k: v for k, v in {
            "block_count": 42, "context_length": 1048576, "embedding_length": 4096, "feed_forward_length": 16384,
            "attention.head_count": 32, "attention.head_count_kv": [4 if l else 8 for l in local],
            "attention.key_length": 128, "vocab_size": 201024, "expert_count": 256, "expert_used_count": 6,
            "expert_feed_forward_length": 2048, "expert_shared_count": 2, "expert_weights_scale": 8.0,
            "attention.sliding_window": 512, "attention.sliding_window_pattern": local, "d_rel": 16,
            "rel_extent": 1024, "shortconv_kernel": 4, "dense_block_count": 2, "logit_scale_denom": 16.0,
            "log_scaling_n_floor": 128000, "log_scaling_alpha": 0.1, "unpadded_vocab_size": 200058}.items()}
        meta["tokenizer.ggml.eos_token_id"] = 200006
        cfg, layers = gi.inkling_config(meta, {"token_embd.weight": {"dims": [4096, 201024]}})
        self.assertEqual((layers, cfg["model_type"]), (42, "inkling"))
        self.assertEqual((cfg["num_key_value_heads"], cfg["swa_num_key_value_heads"]), (8, 4))
        self.assertEqual(cfg["local_layer_ids"], [i for i in range(42) if i % 6 != 5])
        self.assertEqual(cfg["mlp_layer_types"][:3], ["dense", "dense", "sparse"])
        self.assertEqual((cfg["intermediate_size"], cfg["moe_intermediate_size"], cfg["n_shared_experts"]), (16384, 2048, 2))
        self.assertEqual((cfg["unpadded_vocab_size"], cfg["eos_token_id"]), (200058, 200006))


INK2 = dict(D=128, L=4, E=8, K=2, I=64, H=4, HD=32, KVL=2, KVG=1, DR=8, WIN=8, EXT=16, CK=4, V=300, UV=290)
INK2_LOCAL = [True, True, False, True]   # layer 2 global
INK2_SCALED = (0, 1)                     # the NVFP4 layers: experts without their global scale
# Inkling-2-Mini's shape: six layers in blocks of two, the loop over layers 2-3 (one block, global
# layer 3 inside it) for three passes with gates of rank 8, layer 5 global after it
INK2M = dict(INK2, L=6)
INK2M_LOCAL = [True, True, True, False, True, False]
INK2M_LOOP = dict(start=2, end=4, passes=3, rank=8)


def ink2_weights(rng, g=INK2, local_layers=INK2_LOCAL, loop=None):
    """A small Inkling-2 under the checkpoint's own names (model.llm.*), f32, every parameter
    drawn at random: the snapshot's tensors. loop (INK2M_LOOP): Inkling-2-Mini's, its gates on
    the loop's layers and the message queries."""
    D, E, I, H, HD, DR, CK = g["D"], g["E"], g["I"], g["H"], g["HD"], g["DR"], g["CK"]
    r = lambda *s, std=0.08, base=0.0: (base + rng.standard_normal(s) * std).astype(np.float32)
    t = {"model.llm.embed.weight": r(g["V"], D, std=0.5), "model.llm.embed_norm.weight": r(D, std=0.1, base=1.0),
         "model.llm.norm.weight": r(D, std=0.1, base=1.0), "model.llm.unembed.weight": r(g["V"], D, std=0.1),
         "model.llm.attn_res.output_query": r(D, std=0.3)}
    for i, local in enumerate(local_layers):
        p = f"model.llm.layers.{i}."
        kv = (g["KVL"] if local else g["KVG"]) * HD
        if local:
            t[p + "attn_norm.weight"] = r(D, std=0.1, base=1.0)
            t[p + "attn.k_sconv.weight"] = r(kv, CK, std=0.3); t[p + "attn.v_sconv.weight"] = r(kv, CK, std=0.3)
        else:
            for n in "qkv":
                t[p + f"{n}_input_norm.weight"] = r(D, std=0.1, base=1.0)
            for n in "kv":
                t[p + f"attn.{n}_sconv.static_w"] = r(CK, kv, std=0.3)
                t[p + f"attn.{n}_sconv.weight_proj"] = r(kv // HD * CK, D, std=0.05)
        t[p + "mlp_norm.weight"] = r(D, std=0.1, base=1.0)
        t[p + "attn.wq_du.weight"] = r(H * HD, D); t[p + "attn.wk_dv.weight"] = r(kv, D)
        t[p + "attn.wv_dv.weight"] = r(kv, D); t[p + "attn.wr_du.weight"] = r(H * DR, D)
        t[p + "attn.wo_ud.weight"] = r(D, H * HD); t[p + "attn.gate_attn.weight"] = r(H * HD, D)
        t[p + "attn.attn_sink_proj.weight"] = r(H, D)
        t[p + "attn.q_l2_clip.scale"] = r(H, HD, std=0.3, base=1.0); t[p + "attn.rel_l2_clip.scale"] = r(H, DR, std=0.3, base=1.0)
        t[p + "attn.rel_logits_proj.proj"] = r(DR, g["WIN"] if local else g["EXT"], std=0.3)
        t[p + "attn_sconv.weight"] = r(D, CK, std=0.3); t[p + "mlp_sconv.weight"] = r(D, CK, std=0.3)
        t[p + "mlp.gate.weight"] = r(E, D, std=0.2); t[p + "mlp.gate.bias"] = r(E, std=0.1)
        t[p + "mlp.experts.gate_up_proj"] = r(E, 2 * I, D)   # gate rows, then up rows
        t[p + "mlp.experts.down_proj"] = r(E, D, I)
        if i > 0:
            t[f"model.llm.attn_res.attn_queries.{i - 1}"] = r(D, std=0.3) if local else r(3, D, std=0.3)
        t[f"model.llm.attn_res.mlp_queries.{i}"] = r(D, std=0.3)
        if loop and loop["start"] <= i < loop["end"]:
            for c in ("attn", "k", "v", "mlp"):
                t[p + f"controllers.{c}.down_weight"] = r(loop["rank"], 2 * D, std=0.1)
                t[p + f"controllers.{c}.forget_weight"] = r(D, loop["rank"], std=0.3)
                t[p + f"controllers.{c}.gain_weight"] = r(D, loop["rank"], std=0.3)
    if loop:
        n = loop["end"] - loop["start"]
        t["model.llm.middle_cycle_cross_pass_queries"] = r(2 * n, D, std=0.3)      # [q, mlp] a loop layer
        t["model.llm.middle_cycle_cross_pass_kv_queries"] = r(2 * n, D, std=0.3)   # [k, v]
    return t


def write_inkling2(path, t, experts="F32", dense="F32"):
    """The model of ink2_weights as unsloth's Inkling-2 GGUFs lay it out (llama.cpp's inkling2):
    the short convolutions folded with their residual and scale (a global layer's static taps in
    convolution order, its dynamic projection scaled), each layer's attention-residual queries
    under the layer, and the experts of the INK2_SCALED layers stored divided by a global scale an
    expert, which comes as ffn_*_exps.scale (gate's and up's one number, as the NVFP4 w13's amax
    gives it). experts: the routed experts' ggml type, F32 or Q8_0; dense: the attention's
    matrices' and the head's, F32 or Q8_0 (unsloth's are Q6_K and Q8_0). Returns the model the
    file holds: t with each layer's experts and quantized matrices as the engine reads them back
    (dequantized, scale applied)."""
    g = INK2
    D, E, I, CK = g["D"], g["E"], g["I"], g["CK"]
    held = dict(t)
    w = gguf.GGUFWriter(str(path), "inkling2")
    p = "inkling2."
    for key, v in (("block_count", g["L"]), ("context_length", 4096), ("embedding_length", D),
                   ("attention.head_count", g["H"]), ("attention.key_length", g["HD"]), ("vocab_size", g["V"]),
                   ("unpadded_vocab_size", g["UV"]), ("expert_count", E), ("expert_used_count", g["K"]),
                   ("expert_feed_forward_length", I), ("attention.sliding_window", g["WIN"]), ("d_rel", g["DR"]),
                   ("rel_extent", g["EXT"]), ("shortconv_kernel", CK), ("attn_res.block_size", 2),
                   ("log_scaling_n_floor", 4)):
        w.add_uint32(p + key, v)
    w.add_array(p + "attention.head_count_kv", [g["KVL"] if l else g["KVG"] for l in INK2_LOCAL])
    w.add_array(p + "attention.sliding_window_pattern", INK2_LOCAL)
    for key, v in (("expert_weights_scale", 2.0), ("log_scaling_alpha", 0.1), ("qk_clip_threshold", 3.0),
                   ("rel_clip_threshold", 2.0), ("mlp_gate_softcap", 4.0), ("mlp_up_softcap", 25.0),
                   ("final_logit_softcapping", 30.0), ("attention.layer_norm_rms_epsilon", 1e-6)):
        w.add_float32(p + key, v)
    toks = [f"<0x{b:02X}>" if b < 256 else f"t{b}" for b in range(g["V"] - 3)] + ["<|bos|>", "<|eos|>", "<|pad|>"]
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("inkling"); w.add_token_list(toks)
    w.add_token_types([1] * (g["V"] - 3) + [3, 3, 3]); w.add_token_merges([])
    w.add_bos_token_id(g["V"] - 3); w.add_eos_token_id(g["V"] - 2)
    add = lambda name, a: w.add_tensor(name, np.ascontiguousarray(a, dtype=np.float32))
    def exps(name, a, qt=experts):   # the tensor, and its values as the file gives them back
        a = np.ascontiguousarray(a, dtype=np.float32)
        if qt == "F32":
            add(name, a)
            return a
        q = gguf.quants.quantize(a, QT[qt])
        w.add_tensor(name, q, raw_dtype=QT[qt])
        return gguf.quants.dequantize(q, QT[qt]).reshape(a.shape).astype(np.float32)
    fold = lambda c, k: (c + (np.arange(CK) == CK - 1)) / np.sqrt(k)
    m = "model.llm."
    add("token_embd.weight", t[m + "embed.weight"]); add("token_embd_norm.weight", t[m + "embed_norm.weight"])
    add("output_norm.weight", t[m + "norm.weight"])
    held[m + "unembed.weight"] = exps("output.weight", t[m + "unembed.weight"], dense)
    add("output_res_score.weight", t[m + "attn_res.output_query"])
    for i, local in enumerate(INK2_LOCAL):
        s, b = f"{m}layers.{i}.", f"blk.{i}."
        if local:
            add(b + "attn_norm.weight", t[s + "attn_norm.weight"])
            for n in "kv":
                add(b + f"shortconv_{n}.weight", fold(t[s + f"attn.{n}_sconv.weight"], CK + 1))
        else:
            for n in "qkv":
                add(b + f"attn_{n}_in_norm.weight", t[s + f"{n}_input_norm.weight"])
            for n in "kv":
                add(b + f"shortconv_{n}.weight", fold(t[s + f"attn.{n}_sconv.static_w"][::-1].T, 2 * CK + 1))
                add(b + f"shortconv_{n}_dyn.weight", t[s + f"attn.{n}_sconv.weight_proj"] / np.sqrt(2 * CK + 1))
        add(b + "ffn_norm.weight", t[s + "mlp_norm.weight"])
        for gg, hf in (("attn_q", "attn.wq_du.weight"), ("attn_k", "attn.wk_dv.weight"), ("attn_v", "attn.wv_dv.weight"),
                       ("attn_r", "attn.wr_du.weight"), ("attn_output", "attn.wo_ud.weight"),
                       ("attn_gate", "attn.gate_attn.weight"), ("attn_sink_proj", "attn.attn_sink_proj.weight"),
                       ("attn_q_clip", "attn.q_l2_clip.scale"), ("attn_r_clip", "attn.rel_l2_clip.scale"),
                       ("attn_rel_proj", "attn.rel_logits_proj.proj"), ("ffn_gate_inp", "mlp.gate.weight")):
            if gg in ("attn_q", "attn_k", "attn_v", "attn_r", "attn_output", "attn_gate"):
                held[s + hf] = exps(b + gg + ".weight", t[s + hf], dense)
            else:
                add(b + gg + ".weight", t[s + hf])
        add(b + "exp_probs_b.bias", t[s + "mlp.gate.bias"])
        add(b + "shortconv_attn.weight", fold(t[s + "attn_sconv.weight"], CK + 1))
        add(b + "shortconv_mlp.weight", fold(t[s + "mlp_sconv.weight"], CK + 1))
        if i > 0:
            add(b + "attn_res_score.weight", t[f"{m}attn_res.attn_queries.{i - 1}"])
        add(b + "ffn_res_score.weight", t[f"{m}attn_res.mlp_queries.{i}"])
        gu, dn = t[s + "mlp.experts.gate_up_proj"], t[s + "mlp.experts.down_proj"]
        gate, up = gu[:, :I], gu[:, I:]
        if i in INK2_SCALED:
            sg = (np.abs(gu).max(axis=(1, 2)) / 2688.0).astype(np.float32)
            sd = (np.abs(dn).max(axis=(1, 2)) / 2688.0).astype(np.float32)
            gate, up, dn = gate / sg[:, None, None], up / sg[:, None, None], dn / sd[:, None, None]
            add(b + "ffn_gate_exps.scale", sg); add(b + "ffn_up_exps.scale", sg); add(b + "ffn_down_exps.scale", sd)
        else:
            sg = sd = np.ones(E, np.float32)
        hg, hu = exps(b + "ffn_gate_exps.weight", gate), exps(b + "ffn_up_exps.weight", up)
        hd = exps(b + "ffn_down_exps.weight", dn)
        held[s + "mlp.experts.gate_up_proj"] = np.concatenate([hg, hu], axis=1) * sg[:, None, None]
        held[s + "mlp.experts.down_proj"] = hd * sd[:, None, None]
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return held


_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float32)


def nvfp4_rows(a):
    """a [rows, cols] (cols a multiple of 64) as ggml's NVFP4 blocks (gguf-py has no quantizer for
    them): 64 values a block, four unsigned E4M3 scales then 8 bytes a group of 16, byte j its
    values j (low nibble) and 8 + j (high), e2m1 codes. Returns (the bytes [rows, cols / 64 * 36],
    the values they hold)."""
    rows, cols = a.shape
    sb = np.arange(127, dtype=np.int64)
    sb = sb[sb != 0x7F]
    e, m = (sb >> 3) & 15, sb & 7
    sv = np.where(e == 0, m / 512.0, (8 + m) * 2.0 ** (e - 10.0)).astype(np.float32)   # the scales' values
    g = a.reshape(rows, cols // 16, 16)
    amax = np.abs(g).max(axis=2)
    pick = np.abs(sv[None, None, :] - (amax / 6.0)[..., None]).argmin(axis=2)
    pick = np.where(amax > 0, pick, 0)
    scale = np.where(amax > 0, sv[pick], 0.0).astype(np.float32)
    byte = np.where(amax > 0, sb[pick], 0).astype(np.uint8)
    q = np.where(scale[..., None] > 0, np.abs(g) / np.where(scale > 0, scale, 1.0)[..., None], 0.0)
    mag = np.abs(q[..., None] - _E2M1).argmin(axis=-1)
    code = (mag | ((g < 0) & (mag > 0)).astype(np.int64) << 3).astype(np.uint8)
    held = (np.where(code >> 3, -1.0, 1.0) * _E2M1[code & 7] * scale[..., None]).reshape(rows, cols).astype(np.float32)
    code = code.reshape(rows, cols // 64, 4, 16)
    packed = code[..., :8] | (code[..., 8:] << 4)                      # [rows, blocks, 4, 8]
    out = np.concatenate([byte.reshape(rows, cols // 64, 4), packed.reshape(rows, cols // 64, 32)], axis=2)
    return out.reshape(rows, cols // 64 * 36), held


def write_inkling2_mini(path, t, experts="F32", mainline=False, varying=False):
    """The model of ink2_weights(INK2M, loop=INK2M_LOOP) as unsloth's Inkling-2-Mini GGUFs lay it
    out (llama.cpp's later inkling2 names): block_count and the per-layer arrays in application
    order (the loop's passes one after the other), the short convolutions as the checkpoint has
    them but a global layer's static taps in convolution order, the relative bias transposed, an
    expert's gate and up rows in one tensor, the loop's gates under blk.N.loop_* and the message
    queries global. The INK2_SCALED layers' experts divided by their global scale (.scale), as
    the NVFP4 layers'; experts "NVFP4" holds those layers' in NVFP4 blocks and the others' as Q8_0,
    as unsloth's UD-Q4_K_XL does. Returns the model the file holds (t with the experts as read back).
    mainline: as mainline llama.cpp lays it out (inkling2_loop, unsloth's Mainline_Support files):
    the metadata under inkling2_loop.* with the loop as loop.count/start/end, block_count and the
    arrays counting the checkpoint's layers, the gates as loop_{q,k,v,ffn}_ctrl_* and a loop
    layer's queries in blk.N.loop_msg_query, [q, k, v, mlp] (as measured on unsloth's two files);
    varying sets its loop.varying (weights that change between the passes)."""
    g, local_layers, lp = INK2M, INK2M_LOCAL, INK2M_LOOP
    D, E, I, CK, L = g["D"], g["E"], g["I"], g["CK"], g["L"]
    ls, le, P = lp["start"], lp["end"], lp["passes"]
    app = list(range(le)) + [i for _ in range(P - 1) for i in range(ls, le)] + list(range(le, L))
    loop_keys = (("num_loops", P), ("loop.core_start", ls), ("loop.core_end", le), ("loop.gate_rank", lp["rank"]))
    if mainline:
        app = list(range(L))
        loop_keys = (("loop.count", P), ("loop.start", ls), ("loop.end", le), ("loop.gate_rank", lp["rank"]))
    held = dict(t)
    w = gguf.GGUFWriter(str(path), "inkling2_loop" if mainline else "inkling2")
    p = "inkling2_loop." if mainline else "inkling2."
    if mainline:
        w.add_bool(p + "loop.varying", varying)
    for key, v in (("block_count", len(app)), ("context_length", 4096), ("embedding_length", D),
                   ("attention.key_length", g["HD"]), ("attention.key_length_swa", g["HD"]), ("vocab_size", g["V"]),
                   ("vocab_size_unpadded", g["UV"]), ("expert_count", E), ("expert_used_count", g["K"]),
                   ("expert_feed_forward_length", I), ("attention.sliding_window", g["WIN"]),
                   ("attention.relative_length", g["DR"]), ("attention.relative_extent", g["EXT"]),
                   ("shortconv.l_cache", CK), ("attn_res.block_size", 2), ("attention.log_scale_floor", 4)) + loop_keys:
        w.add_uint32(p + key, v)
    w.add_array(p + "attention.head_count", [g["H"]] * len(app))
    w.add_array(p + "attention.head_count_kv", [g["KVL"] if local_layers[a] else g["KVG"] for a in app])
    w.add_array(p + "attention.sliding_window_pattern", [local_layers[a] for a in app])
    for key, v in (("expert_weights_scale", 2.0), ("attention.log_scale_alpha", 0.1), ("attention.qk_clip", 3.0),
                   ("attention.relative_clip", 2.0), ("activation.situ_beta", 4.0), ("activation.situ_linear_beta", 25.0),
                   ("final_logit_softcapping", 30.0), ("attention.layer_norm_rms_epsilon", 1e-6)):
        w.add_float32(p + key, v)
    toks = [f"<0x{b:02X}>" if b < 256 else f"t{b}" for b in range(g["V"] - 3)] + ["<|bos|>", "<|eos|>", "<|pad|>"]
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("inkling"); w.add_token_list(toks)
    w.add_token_types([1] * (g["V"] - 3) + [3, 3, 3]); w.add_token_merges([])
    w.add_bos_token_id(g["V"] - 3); w.add_eos_token_id(g["V"] - 2)
    add = lambda name, a: w.add_tensor(name, np.ascontiguousarray(a, dtype=np.float32))
    def exps(name, a, scaled=False):
        a = np.ascontiguousarray(a, dtype=np.float32)
        qt = experts if experts != "NVFP4" else ("NVFP4" if scaled else "Q8_0")
        if qt == "F32":
            add(name, a)
            return a
        if qt == "NVFP4":
            q, held = nvfp4_rows(a.reshape(-1, a.shape[-1]))
            w.add_tensor(name, q.reshape(*a.shape[:-1], -1), raw_dtype=QT.NVFP4)
            return held.reshape(a.shape)
        q = gguf.quants.quantize(a, QT[qt])
        w.add_tensor(name, q, raw_dtype=QT[qt])
        return gguf.quants.dequantize(q, QT[qt]).reshape(a.shape).astype(np.float32)
    m = "model.llm."
    add("token_embd.weight", t[m + "embed.weight"]); add("token_embd_norm.weight", t[m + "embed_norm.weight"])
    add("output_norm.weight", t[m + "norm.weight"]); add("output.weight", t[m + "unembed.weight"])
    add("output_res_query.weight", t[m + "attn_res.output_query"])
    if not mainline:
        add("loop_res_query.weight", t[m + "middle_cycle_cross_pass_queries"])
        add("loop_kv_res_query.weight", t[m + "middle_cycle_cross_pass_kv_queries"])
    for i, local in enumerate(local_layers):
        s, b = f"{m}layers.{i}.", f"blk.{i}."
        if local:
            add(b + "attn_norm.weight", t[s + "attn_norm.weight"])
            for n in "kv":
                add(b + f"attn_{n}_conv.weight", t[s + f"attn.{n}_sconv.weight"])
        else:
            for n in "qkv":
                add(b + f"attn_{n}_inp_norm.weight", t[s + f"{n}_input_norm.weight"])
            for n in "kv":
                add(b + f"attn_{n}_conv.weight", t[s + f"attn.{n}_sconv.static_w"][::-1].T)
                add(b + f"attn_{n}_conv_proj.weight", t[s + f"attn.{n}_sconv.weight_proj"])
        add(b + "ffn_norm.weight", t[s + "mlp_norm.weight"])
        for gg, hf in (("attn_q", "attn.wq_du.weight"), ("attn_k", "attn.wk_dv.weight"), ("attn_v", "attn.wv_dv.weight"),
                       ("attn_rel", "attn.wr_du.weight"), ("attn_output", "attn.wo_ud.weight"),
                       ("attn_gate", "attn.gate_attn.weight"), ("attn_sink_proj", "attn.attn_sink_proj.weight"),
                       ("attn_q_clip", "attn.q_l2_clip.scale"), ("attn_rel_clip", "attn.rel_l2_clip.scale"),
                       ("ffn_gate_inp", "mlp.gate.weight"), ("attn_post_conv", "attn_sconv.weight"),
                       ("ffn_post_conv", "mlp_sconv.weight")):
            add(b + gg + ".weight", t[s + hf])
        add(b + "attn_rel_bias.weight", t[s + "attn.rel_logits_proj.proj"].T)
        add(b + "exp_probs_b.bias", t[s + "mlp.gate.bias"])
        if i > 0:
            add(b + "attn_res_query.weight", t[f"{m}attn_res.attn_queries.{i - 1}"])
        add(b + "ffn_res_query.weight", t[f"{m}attn_res.mlp_queries.{i}"])
        if ls <= i < le:
            for c, mc in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")):
                for kind in ("down", "forget", "gain"):
                    add(b + (f"loop_{mc}_ctrl_{kind}.weight" if mainline else f"loop_{c}_{kind}.weight"),
                        t[s + f"controllers.{c}.{kind}_weight"])
            if mainline:
                j, q, kv = i - ls, t[m + "middle_cycle_cross_pass_queries"], t[m + "middle_cycle_cross_pass_kv_queries"]
                add(b + "loop_msg_query.weight", np.stack([q[2 * j], kv[2 * j], kv[2 * j + 1], q[2 * j + 1]]))
        gu, dn = t[s + "mlp.experts.gate_up_proj"], t[s + "mlp.experts.down_proj"]
        if i in INK2_SCALED:
            sg = (np.abs(gu).max(axis=(1, 2)) / 2688.0).astype(np.float32)
            sd = (np.abs(dn).max(axis=(1, 2)) / 2688.0).astype(np.float32)
            gu, dn = gu / sg[:, None, None], dn / sd[:, None, None]
            add(b + "ffn_gate_up_exps.scale", sg); add(b + "ffn_down_exps.scale", sd)
        else:
            sg = sd = np.ones(E, np.float32)
        sc = i in INK2_SCALED
        held[s + "mlp.experts.gate_up_proj"] = exps(b + "ffn_gate_up_exps.weight", gu, sc) * sg[:, None, None]
        held[s + "mlp.experts.down_proj"] = exps(b + "ffn_down_exps.weight", dn, sc) * sd[:, None, None]
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return held


INK2V = dict(D=32, L=2, H=2, I=64, P=4, M=2, G=4, PROJ=64, IMG=292)   # IMG: the picture's token, past the unpadded vocabulary


def write_inkling2_mmproj(path, rng):
    """A tiny vision tower as unsloth's mmproj-*.gguf lays Inkling-2's out (architecture clip,
    projector inkling2, v.* and mm.* names, the patch embedding a convolution [D][3][P][P], the
    matrices F16). Returns its tensors under the checkpoint's names as the file gives them back,
    and the checkpoint's vision_config."""
    g = INK2V
    D, L, H, I, P, M, G, PROJ = g["D"], g["L"], g["H"], g["I"], g["P"], g["M"], g["G"], g["PROJ"]
    r = lambda *s, std=0.08, base=0.0: (base + rng.standard_normal(s) * std).astype(np.float32)
    w = gguf.GGUFWriter(str(path), "clip")
    w.add_string("clip.projector_type", "inkling2"); w.add_bool("clip.has_vision_encoder", True)
    for key, v in (("patch_size", P), ("embedding_length", D), ("feed_forward_length", I), ("block_count", L),
                   ("attention.head_count", H), ("projector.scale_factor", M), ("image_size", P * G),
                   ("projection_dim", INK2["D"])):
        w.add_uint32("clip.vision." + key, v)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-5)
    held, V = {}, "model.visual."
    def mat(name, hf, a):
        q = np.ascontiguousarray(a).astype(np.float16)
        w.add_tensor(name, q); held[hf] = q.astype(np.float32)
    def vec(name, hf, a):
        w.add_tensor(name, np.ascontiguousarray(a, dtype=np.float32)); held[hf] = a
    vec("v.class_embd", V + "backbone.embeddings.class_embedding", r(D, std=0.3))
    vec("v.class_pos_embd", V + "backbone.embeddings.cls_position_embedding", r(D, std=0.3))
    conv = r(D, 3, P, P, std=0.1).astype(np.float16)   # the file's; the checkpoint's rows are [P][P][3]
    w.add_tensor("v.patch_embd.weight", conv)
    held[V + "backbone.embeddings.patch_embedding.weight"] = conv.astype(np.float32).transpose(0, 2, 3, 1).reshape(D, -1)
    pos = r(G, G, D, std=0.3)
    w.add_tensor("v.position_embd.weight", pos)
    held[V + "backbone.embeddings.position_embedding"] = pos.reshape(G * G, D)
    vec("v.pre_ln.weight", V + "backbone.ln_pre.weight", r(D, std=0.1, base=1.0))
    vec("v.pre_ln.bias", V + "backbone.ln_pre.bias", r(D, std=0.1))
    for i in range(L):
        b, h = f"v.blk.{i}.", f"{V}backbone.layers.{i}."
        for gg_, hf in (("ln1", "ln_1"), ("ln2", "ln_2")):
            vec(b + gg_ + ".weight", h + hf + ".weight", r(D, std=0.1, base=1.0)); vec(b + gg_ + ".bias", h + hf + ".bias", r(D, std=0.1))
        vec(b + "ls1.weight", h + "ls_1.gamma", r(D, std=0.3, base=1.0)); vec(b + "ls2.weight", h + "ls_2.gamma", r(D, std=0.3, base=1.0))
        for gg_, hf, o, n in (("attn_q", "self_attn.q_proj", D, D), ("attn_k", "self_attn.k_proj", D, D),
                              ("attn_v", "self_attn.v_proj", D, D), ("attn_out", "self_attn.out_proj", D, D),
                              ("ffn_up", "mlp.c_fc", I, D), ("ffn_down", "mlp.c_proj", D, I)):
            mat(b + gg_ + ".weight", h + hf + ".weight", r(o, n, std=0.15)); vec(b + gg_ + ".bias", h + hf + ".bias", r(o, std=0.05))
    mat("mm.up.weight", V + "proj_in.weight", r(PROJ, M * M * D, std=0.1))
    mat("mm.down.weight", V + "proj_out.weight", r(INK2["D"], PROJ, std=0.1))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    vc = {"native_patch_size": P, "adapter_merge_size": M, "projection_hidden_dim": PROJ, "hidden_size": D,
          "num_hidden_layers": L, "num_attention_heads": H, "intermediate_size": I, "posemb_grid_size": G,
          "layer_norm_eps": 1e-5}
    return held, vc


def write_inkling2_pair(root, experts="F32", seed=11, dense="F32", vision=False):
    """root/ink2.gguf imported into root/gg, and root/snap: the model the file holds as a
    checkpoint (safetensors under the official names, its experts as the file gives them back,
    the config the import wrote). Returns (gg, snap)."""
    sys.path.insert(0, str(HERE / "tools"))
    import convert_inkling2_int4 as cv
    root = Path(root)
    t = write_inkling2(root / "ink2.gguf", ink2_weights(np.random.default_rng(seed)), experts, dense)
    if vision:   # the tower's own GGUF next to the model, which the import links
        vt, vc = write_inkling2_mmproj(root / "mmproj-ink2.gguf", np.random.default_rng(seed + 1))
        t.update(vt)
    p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(root / "ink2.gguf"), str(root / "gg")],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        raise AssertionError(p.stdout.decode())
    cfg = json.loads((root / "gg" / "config.json").read_text())
    if vision:
        if cfg.get("vision_config") != vc:
            raise AssertionError(f"the import's vision_config {cfg.get('vision_config')} is not {vc}")
        cfg["image_token_id"] = INK2V["IMG"]   # the real model's is the engine's default (200054)
        (root / "gg" / "config.json").write_text(json.dumps(cfg))
    snap = root / "snap"
    snap.mkdir()
    cv.write_safetensors(str(snap / "model.safetensors"), {k: ("F32", v.shape, v.tobytes()) for k, v in t.items()})
    (snap / "config.json").write_text(json.dumps(cfg))
    return root / "gg", snap


def write_inkling2_mini_pair(root, experts="F32", seed=13, mainline=False):
    """write_inkling2_pair's for Inkling-2-Mini: root/mini.gguf imported into root/gg, and
    root/snap the model the file holds under the official names, with the import's config.
    mainline: the file in mainline llama.cpp's layout (write_inkling2_mini)."""
    sys.path.insert(0, str(HERE / "tools"))
    import convert_inkling2_int4 as cv
    root = Path(root)
    t = write_inkling2_mini(root / "mini.gguf", ink2_weights(np.random.default_rng(seed), INK2M, INK2M_LOCAL, INK2M_LOOP),
                            experts, mainline)
    p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(root / "mini.gguf"), str(root / "gg")],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        raise AssertionError(p.stdout.decode())
    cfg = json.loads((root / "gg" / "config.json").read_text())
    snap = root / "snap"
    snap.mkdir()
    cv.write_safetensors(str(snap / "model.safetensors"), {k: ("F32", v.shape, v.tobytes()) for k, v in t.items()})
    (snap / "config.json").write_text(json.dumps(cfg))
    return root / "gg", snap


class Inkling2Config(unittest.TestCase):
    """llama.cpp's inkling2 as the inkling engine's flat inkling2_text config.json."""
    @unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
    def test_the_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            gg, _ = write_inkling2_pair(tmp)
            cfg = json.loads((gg / "config.json").read_text())
            self.assertEqual(cfg["model_type"], "inkling2_text")
            self.assertEqual(cfg["layer_types"], ["hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid_sliding"])
            self.assertEqual((cfg["num_key_value_heads"], cfg["swa_num_key_value_heads"]), (1, 2))
            self.assertEqual((cfg["d_rel"], cfg["rel_extent"], cfg["sliding_window_size"], cfg["conv_kernel_size"]), (8, 16, 8, 4))
            self.assertEqual((cfg["n_routed_experts"], cfg["num_experts_per_tok"], cfg["route_scale"]), (8, 2, 2.0))
            self.assertEqual((cfg["mlp_gate_softcap"], cfg["mlp_up_softcap"], cfg["n_layers_per_attn_res_block"]), (4.0, 25.0, 2))
            self.assertEqual((cfg["vocab_size"], cfg["unpadded_vocab_size"]), (300, 290))

    @unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
    def test_the_mini_config(self):
        """Inkling-2-Mini's later metadata names and its loop: block_count counts the passes, the
        checkpoint's layers are fewer, and their types come from the arrays' application order."""
        with tempfile.TemporaryDirectory() as tmp:
            gg, _ = write_inkling2_mini_pair(tmp)
            cfg = json.loads((gg / "config.json").read_text())
            self.assertEqual(cfg["model_type"], "inkling2_loop_text")
            self.assertEqual(cfg["num_hidden_layers"], 6)
            self.assertEqual(cfg["layer_types"], ["hybrid_sliding" if l else "hybrid" for l in INK2M_LOCAL])
            self.assertEqual((cfg["loop_layer_index_start"], cfg["loop_layer_index_end"], cfg["loop_num_passes"],
                              cfg["loop_gate_rank"]), (2, 4, 3, 8))
            self.assertEqual((cfg["d_rel"], cfg["rel_extent"], cfg["conv_kernel_size"], cfg["log_scaling_n_floor"]), (8, 16, 4, 4))
            self.assertEqual((cfg["qk_l2_clip_threshold"], cfg["rel_l2_clip_threshold"]), (3.0, 2.0))
            self.assertEqual((cfg["mlp_gate_softcap"], cfg["mlp_up_softcap"]), (4.0, 25.0))
            self.assertEqual((cfg["vocab_size"], cfg["unpadded_vocab_size"]), (300, 290))

    @unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
    def test_the_mainline_mini_config(self):
        """Mainline llama.cpp's inkling2_loop (block_count the checkpoint's layers, the loop as
        loop.count/start/end): the same config.json as unsloth's inkling2 file of the same model."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "u").mkdir(); (Path(tmp) / "m").mkdir()
            a, _ = write_inkling2_mini_pair(Path(tmp) / "u")
            b, _ = write_inkling2_mini_pair(Path(tmp) / "m", mainline=True)
            ca, cb = json.loads((a / "config.json").read_text()), json.loads((b / "config.json").read_text())
            self.assertEqual((ca.pop("colibri_gguf")["arch"], cb.pop("colibri_gguf")["arch"]), ("inkling2", "inkling2_loop"))
            self.assertEqual(cb, ca)

    @unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
    def test_the_mainline_loop_varying_is_refused(self):
        """loop.varying (weights that change between the passes, which the Mini does not have) is refused."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mini.gguf"
            write_inkling2_mini(path, ink2_weights(np.random.default_rng(13), INK2M, INK2M_LOCAL, INK2M_LOOP),
                                mainline=True, varying=True)
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(path), str(Path(tmp) / "gg")],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("loop.varying", p.stdout.decode())


INKLING = HERE / ("inkling.exe" if sys.platform == "win32" else "inkling")


def inkling_run(snap, env=None, image=None):
    """The inkling engine's greedy tokens for a fixed prompt (oracle mode on a reference with
    the prompt only) and its last prompt position's logits. image: (pixel_values, rows, cols), a
    picture of rows x cols tokens among the prompt's."""
    with tempfile.TemporaryDirectory() as tmp:
        ref, dump = Path(tmp) / "ref.json", Path(tmp) / "logits.bin"
        prompt = [5, 77, 13, 201, 42, 9, 150, 33, 61, 18, 240, 7]
        extra = {}
        if image is not None:
            pix, rows, cols = image
            prompt = prompt[:4] + [INK2V["IMG"]] * (rows * cols) + prompt[4:]
            extra = {"pixel_values": [float(v) for v in pix], "image_grid_thw": [1, rows, cols]}
        ref.write_text(json.dumps({"prompt_ids": prompt, "full_ids": prompt + [0] * 12, **extra}))
        p = subprocess.run([str(INKLING), "4", "0", str(ref)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           env=dict(os.environ, SNAP=str(snap), DUMP=str(dump), NOGPU="1", OMP_NUM_THREADS="2", **(env or {})))
        out = p.stdout.decode("utf-8", "replace")
        line = [l for l in out.splitlines() if l.startswith("C engine")]
        if not line:
            raise AssertionError(f"inkling produced no tokens (rc {p.returncode}):\n{out[-2000:]}")
        return line[-1].split(":", 1)[1].split(), np.fromfile(dump, np.float32)


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
@unittest.skipUnless(INKLING.is_file(), "inkling is not built")
class Inkling2Gguf(unittest.TestCase):
    """An Inkling-2 GGUF reads as the checkpoint it came from: the engine's tokens and logits
    from the imported GGUF (folded convolutions, queries by layer, experts without their global
    scale) against the same model as safetensors under the official names."""
    def test_the_gguf_is_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            gg, snap = write_inkling2_pair(tmp)
            tg, lg = inkling_run(gg)
            ts, ls = inkling_run(snap)
            self.assertEqual(tg, ts)
            self.assertLess(float(np.abs(lg - ls).max()), 1e-3 * max(1.0, float(np.abs(ls).max())))

    def test_the_mini_gguf_is_the_checkpoint(self):
        """Inkling-2-Mini as unsloth's files lay it out (the later names, the loop's gates and
        queries, gate and up in one tensor): tokens and logits against the safetensors."""
        with tempfile.TemporaryDirectory() as tmp:
            gg, snap = write_inkling2_mini_pair(tmp)
            tg, lg = inkling_run(gg)
            ts, ls = inkling_run(snap)
            self.assertEqual(tg, ts)
            self.assertLess(float(np.abs(lg - ls).max()), 1e-3 * max(1.0, float(np.abs(ls).max())))

    def test_the_mainline_mini_gguf_is_the_checkpoint(self):
        """Inkling-2-Mini in mainline llama.cpp's layout (inkling2_loop: the gates under other names,
        a loop layer's queries in its own tensor): tokens and logits against the safetensors, and
        bit for bit the logits of unsloth's inkling2 file of the same model."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "m").mkdir(); (Path(tmp) / "u").mkdir()
            gg, snap = write_inkling2_mini_pair(Path(tmp) / "m", mainline=True)
            gu, _ = write_inkling2_mini_pair(Path(tmp) / "u")
            tg, lg = inkling_run(gg)
            ts, ls = inkling_run(snap)
            tu, lu = inkling_run(gu)
            self.assertEqual(tg, ts)
            self.assertLess(float(np.abs(lg - ls).max()), 1e-3 * max(1.0, float(np.abs(ls).max())))
            self.assertEqual(tg, tu)
            self.assertEqual(lg.tobytes(), lu.tobytes())

    def test_the_mini_nvfp4_experts(self):
        """The scaled layers' experts as NVFP4 blocks, the others Q8_0 (UD-Q4_K_XL's layout): the
        float kernels (GQ_EXACT=1) on the file against its weights as f32."""
        with tempfile.TemporaryDirectory() as tmp:
            gg, snap = write_inkling2_mini_pair(tmp, experts="NVFP4")
            tg, lg = inkling_run(gg, {"GQ_EXACT": "1"})
            ts, ls = inkling_run(snap)
            self.assertEqual(tg, ts)
            self.assertLess(float(np.abs(lg - ls).max()), 1e-3 * max(1.0, float(np.abs(ls).max())))

    def test_the_mini_loop_runs(self):
        """The loop is read and run: the same file with one pass answers otherwise."""
        with tempfile.TemporaryDirectory() as tmp:
            gg, _ = write_inkling2_mini_pair(tmp)
            _, lg = inkling_run(gg)
            cfg = json.loads((gg / "config.json").read_text())
            cfg["loop_num_passes"] = 1
            (gg / "config.json").write_text(json.dumps(cfg))
            _, l1 = inkling_run(gg)
            self.assertGreater(float(np.abs(lg - l1).max()), 1e-3)

    def test_q8_0_experts(self):
        """Q8_0 blocks, the NVFP4 layers' holding W / scale: the float kernels (GQ_EXACT=1) on the
        file against its weights as f32. The integer kernels quantize the activations too, and
        this small random net makes about 1% of that noise a call anything from 2% to 100% of
        the logits: their tokens are the device gates' business (tests/vulkan_engines.sh)."""
        with tempfile.TemporaryDirectory() as tmp:
            gg, snap = write_inkling2_pair(tmp, experts="Q8_0")
            tg, lg = inkling_run(gg, {"GQ_EXACT": "1"})
            ts, ls = inkling_run(snap)
            self.assertEqual(tg, ts)
            self.assertLess(float(np.abs(lg - ls).max()), 1e-3 * max(1.0, float(np.abs(ls).max())))

    def test_the_vision_tower_from_its_mmproj(self):
        """unsloth's mmproj-*.gguf beside the model: the import links it and writes vision_config,
        the engine reads the tower under the checkpoint's names (the patch embedding from the
        file's convolution); a picture in the prompt gives the checkpoint's tokens and logits."""
        with tempfile.TemporaryDirectory() as tmp:
            gg, snap = write_inkling2_pair(tmp, vision=True)
            tile = INK2V["P"] * INK2V["M"]
            pix = np.random.default_rng(3).uniform(-1, 1, 2 * tile * tile * 3).astype(np.float32)
            tg, lg = inkling_run(gg, image=(pix, 1, 2))
            ts, ls = inkling_run(snap, image=(pix, 1, 2))
            self.assertEqual(tg, ts)
            self.assertLess(float(np.abs(lg - ls).max()), 1e-4 * max(1.0, float(np.abs(ls).max())))
            other = np.random.default_rng(4).uniform(-1, 1, pix.size).astype(np.float32)
            _, lo = inkling_run(gg, image=(other, 1, 2))   # another picture, other logits: the tower ran
            self.assertGreater(float(np.abs(lo - lg).max()), 1e-3)

    def test_q8_0_dense(self):
        """The attention's matrices and the head as Q8_0 blocks too, as unsloth's files hold them
        quantized: the float kernels on the file against its weights as f32."""
        with tempfile.TemporaryDirectory() as tmp:
            gg, snap = write_inkling2_pair(tmp, experts="Q8_0", dense="Q8_0")
            tg, lg = inkling_run(gg, {"GQ_EXACT": "1"})
            ts, ls = inkling_run(snap)
            self.assertEqual(tg, ts)
            self.assertLess(float(np.abs(lg - ls).max()), 1e-3 * max(1.0, float(np.abs(ls).max())))


class GlmDsaConfig(unittest.TestCase):
    """llama.cpp's glm-dsa as the colibri engine's config.json, from unsloth's GLM-5.3 header:
    MLA's head dims from the _mla lengths, the NextN block past the model's layers, every
    layer's indexer its own when its weights are in the file."""
    def test_glm53_metadata(self):
        import tools.gguf_import as gi
        p = "glm-dsa."
        meta = {p + k: v for k, v in {
            "block_count": 79, "context_length": 1048576, "embedding_length": 6144, "feed_forward_length": 12288,
            "attention.head_count": 64, "attention.head_count_kv": 1, "rope.freq_base": 8000000.0,
            "attention.layer_norm_rms_epsilon": 1e-5, "expert_count": 256, "expert_used_count": 8,
            "expert_group_count": 1, "expert_group_used_count": 1, "expert_gating_func": 2,
            "attention.key_length": 576, "attention.value_length": 512, "leading_dense_block_count": 3,
            "vocab_size": 154880, "attention.q_lora_rank": 2048, "attention.kv_lora_rank": 512,
            "attention.key_length_mla": 256, "attention.value_length_mla": 256, "expert_feed_forward_length": 2048,
            "expert_shared_count": 1, "expert_weights_scale": 2.5, "expert_weights_norm": True,
            "rope.dimension_count": 64, "nextn_predict_layers": 1, "attention.indexer.head_count": 32,
            "attention.indexer.key_length": 128, "attention.indexer.top_k": 2048}.items()}
        meta["tokenizer.ggml.eos_token_id"] = 154820
        tensors = {"token_embd.weight": {"dims": [6144, 154880]}, "output.weight": {"dims": [6144, 154880]},
                   "blk.78.nextn.eh_proj.weight": {"dims": [12288, 6144]},
                   **{f"blk.{i}.indexer.attn_q_b.weight": {"dims": [2048, 4096]} for i in range(79) if i != 7}}
        cfg, layers = gi.glmdsa_config(meta, tensors)
        self.assertEqual((layers, cfg["model_type"], cfg["num_nextn_predict_layers"]), (78, "glm_moe_dsa", 1))
        self.assertEqual((cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]), (192, 64, 256))
        self.assertEqual((cfg["q_lora_rank"], cfg["kv_lora_rank"], cfg["first_k_dense_replace"]), (2048, 512, 3))
        self.assertEqual((cfg["routed_scaling_factor"], cfg["rope_parameters"]["rope_theta"]), (2.5, 8000000.0))
        self.assertEqual(len(cfg["indexer_types"]), 78)
        self.assertEqual(cfg["indexer_types"][7], "shared")
        self.assertEqual(cfg["indexer_types"].count("full"), 77)
        self.assertFalse(cfg["tie_word_embeddings"])
        del tensors["blk.78.nextn.eh_proj.weight"]   # a file without its NextN block: every block a layer
        self.assertEqual(gi.glmdsa_config(meta, tensors)[1], 79)


COLIBRI = HERE / ("colibri.exe" if sys.platform == "win32" else "colibri")


@unittest.skipUnless(np is not None and gguf is not None, "numpy and gguf-py are needed")
class GlmDsaSharedIndexer(unittest.TestCase):
    """unsloth's GLM-5.3 holds a shared indexer layer's weights as a copy of the full layer's it
    reuses: the import reads such a layer as shared, and the engine, given a folder imported
    before (every layer full), finds the copies and computes what the shared folder does, the
    DSA selection on past the fourth position (DSA_TOPK=4)."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); d = Path(cls.tmp.name)
        cls.src = d / "glm.gguf"
        write_glmdsa(cls.src, np.random.default_rng(9), copies=(2, 3))
        cls.dir = d / "glm"
        p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(cls.src), str(cls.dir)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert p.returncode == 0, p.stdout.decode(errors="replace")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_import_reads_the_copies_as_shared(self):
        cfg = json.loads((self.dir / "config.json").read_text())
        self.assertEqual(cfg["indexer_types"], ["full", "full", "shared", "shared"])

    @unittest.skipUnless(COLIBRI.is_file(), "colibri is not built")
    def test_engine_finds_the_copies_in_an_older_folder(self):
        import shutil
        old = Path(self.tmp.name) / "glm_old"
        shutil.copytree(self.dir, old)
        cfg = json.loads((old / "config.json").read_text())
        cfg["indexer_types"] = ["full"] * 4
        (old / "config.json").write_text(json.dumps(cfg))
        ref = Path(self.tmp.name) / "ref.json"
        ref.write_text(json.dumps({"prompt_ids": [5, 6, 7, 8, 20, 21, 22, 23],
                                   "full_ids": [5, 6, 7, 8, 20, 21, 22, 23, 1, 2, 3, 4, 5, 6, 7, 8]}))
        out = {}
        for tag, snap in (("new", self.dir), ("old", old)):
            dump = Path(self.tmp.name) / f"{tag}.f32"
            p = subprocess.run([str(COLIBRI), "64", "16", "16"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env=dict(os.environ, SNAP=str(snap), REF=str(ref), DSA_TOPK="4", DUMP=str(dump), USAGE_SAVE="0",
                                        COLI_USAGE=str(Path(self.tmp.name) / f"{tag}.usage"), OMP_NUM_THREADS="2",
                                        COLI_NO_OMP_TUNE="1", COLI_SPEC_GATE="0"))
            text = p.stdout.decode(errors="replace")
            out[tag] = (text, dump.read_bytes() if dump.is_file() else b"")
        self.assertNotIn("hold the indexer of the layer before", out["new"][0])
        self.assertIn("[DSA] 2 layers hold the indexer of the layer before as a copy", out["old"][0])
        self.assertTrue(out["new"][1])
        self.assertEqual(out["new"][1], out["old"][1])


class Mimo2Config(unittest.TestCase):
    """llama.cpp's mimo2 as the mimo engine's config.json, from MiMo-V2.6-Flash's header: the
    layer kinds and their KV heads from the pattern, the sinks from the sliding layers'
    tensors, qkv as one [Q|K|V], the rotary width the engine rounds to 64."""
    def test_flash_metadata(self):
        import tools.gguf_import as gi
        p = "mimo2."
        pattern = [0] + [1, 1, 1, 1, 0] * 9 + [1, 1] + [1, 1, 1]   # 48 layers + 3 NextN
        meta = {p + k: v for k, v in {
            "block_count": 51, "context_length": 1048576, "embedding_length": 4096, "feed_forward_length": 16384,
            "attention.head_count": 64, "attention.head_count_kv": [4 if x == 0 else 8 for x in pattern],
            "rope.freq_base": 10000000.0, "rope.freq_base_swa": 10000.0, "expert_count": 256, "expert_used_count": 8,
            "attention.key_length": 192, "attention.value_length": 128, "attention.sliding_window": 128,
            "attention.sliding_window_pattern": pattern, "expert_feed_forward_length": 2048,
            "rope.dimension_count": 64, "attention.layer_norm_rms_epsilon": 1e-6,
            "attention.value_scale": 0.707, "nextn_predict_layers": 3}.items()}
        tensors = {"token_embd.weight": {"dims": [4096, 152576]}, "output.weight": {"dims": [4096, 152576]},
                   **{f"blk.{i}.ffn_gate_exps.weight": {} for i in range(1, 48)},
                   **{f"blk.{i}.attn_sinks.weight": {} for i in range(48) if pattern[i] == 1}}
        cfg, layers = gi.mimo2_config(meta, tensors)
        self.assertEqual((layers, cfg["model_type"], cfg["qkv_shards"]), (48, "mimo_v2", 1))
        self.assertEqual((cfg["num_key_value_heads"], cfg["swa_num_key_value_heads"]), (4, 8))
        self.assertEqual(cfg["hybrid_layer_pattern"], pattern[:48])
        self.assertEqual(cfg["moe_layer_freq"], [0] + [1] * 47)
        self.assertEqual((cfg["add_full_attention_sink_bias"], cfg["add_swa_attention_sink_bias"]), (False, True))
        self.assertEqual(int(cfg["head_dim"] * cfg["partial_rotary_factor"]), 64)
        self.assertEqual((cfg["rope_theta"], cfg["swa_rope_theta"], cfg["sliding_window"]), (10000000.0, 10000.0, 128))


MIMO = HERE / ("mimo.exe" if sys.platform == "win32" else "mimo")


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
@unittest.skipUnless(MIMO.is_file(), "mimo is not built")
class MimoGguf(unittest.TestCase):
    """A mimo2 GGUF of block types (write_mimo2: K-quant and IQ2_XXS experts, a Q8_0 and Q4_K
    trunk, a Q6_K head, a Q8_0 embedding) on the mimo engine's CPU: the link directory and the
    copy container give the same tokens, on the integer and on the float path."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); d = Path(cls.tmp.name)
        src = d / "tiny-mimo2.gguf"
        write_mimo2(src, np.random.default_rng(5))
        for mode in ("link", "copy"):
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(src), str(d / mode), "--mode", mode],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert p.returncode == 0, p.stdout.decode()
        cls.dir = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tokens(self, mode, env=None):
        p = subprocess.run([str(MIMO), str(self.dir / mode), "--ids", "5 6 7 8 20 21 22 23", "--ngen", "6"],
                           env=dict(os.environ, COLI_TEMP="0", OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1", **(env or {})),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-2000:])
        err = p.stderr.decode("utf-8", "replace")
        self.assertIn("GGUF experts: IQ2_XXS gate", err)
        lines = [l for l in p.stdout.decode().splitlines() if l.strip()]
        self.assertTrue(lines, err[-2000:])
        return lines[-1].split()

    def test_same_tokens_from_link_and_copy(self):
        for env in ({}, {"GQ_EXACT": "1"}):
            link, copy = self.tokens("link", env), self.tokens("copy", env)
            self.assertEqual(len(link), 6, link)
            self.assertEqual(link, copy, env)


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
class MimoMtpGguf(unittest.TestCase):
    """MiMo's MTP layers in their own GGUF beside the model (mtp-*.gguf in the parent folder, as
    published): the import links it in gguf.json "mtp" and writes num_nextn_predict_layers; one of
    another model (another block count) is named and left out; the CPU engine, which drafts
    nothing, reads the directory and gives the tokens it gives without the file."""
    def test_linked_and_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp); (d / "Q").mkdir()
            src = d / "Q" / "tiny-mimo2.gguf"
            write_mimo2(src, np.random.default_rng(5))
            write_mimo2_mtp(d / "mtp-tiny-Q8_0.gguf", np.random.default_rng(7))
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(src), str(d / "out")],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(p.returncode, 0, p.stdout.decode())
            self.assertIn("MTP layers:", p.stdout.decode())
            link = json.loads((d / "out" / "gguf.json").read_text())
            self.assertEqual(Path(link["mtp"]).name, "mtp-tiny-Q8_0.gguf")
            self.assertEqual(json.loads((d / "out" / "config.json").read_text())["num_nextn_predict_layers"], 2)
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(src), str(d / "plain"), "--no-mtp"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(p.returncode, 0, p.stdout.decode())
            self.assertNotIn("mtp", json.loads((d / "plain" / "gguf.json").read_text()))
            if MIMO.is_file():
                def toks(where):
                    r = subprocess.run([str(MIMO), str(where), "--ids", "5 6 7 8 20 21", "--ngen", "4"],
                                       env=dict(os.environ, COLI_TEMP="0", OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1"),
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    self.assertEqual(r.returncode, 0, r.stderr.decode("utf-8", "replace")[-2000:])
                    return r.stdout.decode().split()
                self.assertEqual(toks(d / "out"), toks(d / "plain"))

    def test_another_models_layers_left_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp); (d / "Q").mkdir()
            src = d / "Q" / "tiny-mimo2.gguf"
            write_mimo2(src, np.random.default_rng(5))
            write_mimo2_mtp(d / "mtp-other-Q8_0.gguf", np.random.default_rng(7), layers=6)
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(src), str(d / "out")],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(p.returncode, 0, p.stdout.decode())
            self.assertIn("not this model's MTP layers", p.stdout.decode())
            self.assertNotIn("mtp", json.loads((d / "out" / "gguf.json").read_text()))
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(src), str(d / "named"),
                                "--mtp", str(d / "mtp-other-Q8_0.gguf")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertNotEqual(p.returncode, 0)


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
class KimiK3Gguf(unittest.TestCase):
    """A published kimi-k3 GGUF: the checkpoint's text_config from the keys (KDA layers by
    head_count_kv, MLA's own head sizes) and the kimi-k2 split, as tools/k3_tokenizer.py's."""
    def test_the_config_and_the_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_kimik3(d / "k3.gguf", np.random.default_rng(6))
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(d / "k3.gguf"), str(d / "out")],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(p.returncode, 0, p.stdout.decode())
            cfg = json.loads((d / "out" / "config.json").read_text())
            t = cfg["text_config"]
            self.assertEqual(cfg["model_type"], "kimi_k3")
            self.assertEqual({k: t[k] for k in ("model_type", "num_hidden_layers", "first_k_dense_replace", "qk_nope_head_dim",
                                                "qk_rope_head_dim", "v_head_dim", "routed_expert_hidden_size",
                                                "num_shared_experts", "attn_res_block_size")},
                             {"model_type": "kimi_linear", "num_hidden_layers": 5, "first_k_dense_replace": 1,
                              "qk_nope_head_dim": 32, "qk_rope_head_dim": 16, "v_head_dim": 32,
                              "routed_expert_hidden_size": 256, "num_shared_experts": 1, "attn_res_block_size": 2})
            self.assertEqual(t["linear_attn_config"]["kda_layers"], [1, 2, 3, 5])
            sys.path.insert(0, str(HERE / "tools"))
            import k3_tokenizer
            tok = json.loads((d / "out" / "tokenizer.json").read_text())
            self.assertEqual(tok["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"], k3_tokenizer.PAT)

    def test_a_gating_other_than_sigmoid_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_kimik3(d / "k3.gguf", np.random.default_rng(6))
            r = gguf.GGUFReader(str(d / "k3.gguf"))
            meta = {}
            for k, f in r.fields.items():
                if k.startswith("kimi-k3.") and len(f.data) == 1:
                    meta[k] = f.parts[f.data[0]].tolist()[0]
                elif k.startswith("kimi-k3."):
                    meta[k] = [f.parts[i].tolist()[0] for i in f.data]
            tensors = {t.name: {"dims": [int(x) for x in t.shape]} for t in r.tensors}
            sys.path.insert(0, str(HERE / "tools"))
            import gguf_import as gi
            cfg, layers = gi.kimik3_config(meta, tensors)
            self.assertEqual(layers, 5)
            with self.assertRaises(SystemExit):
                gi.kimik3_config(dict(meta, **{"kimi-k3.expert_gating_func": 1}), tensors)


class DeepSeek41Config(unittest.TestCase):
    """antirez's deepseek41: the checkpoint's config.json from deepseek41.config as it is, and
    the engram sidecar (dsv41_engram.json, which tools/prepare_dsv41.py builds from the
    checkpoint) from the file's engram metadata; the planner keeps the tables out of RAM."""
    TEXT = {"num_hidden_layers": 2, "engram_layer_ids": [1], "engram_max_ngram_size": 3,
            "engram_n_heads": 2, "engram_head_dim": 32, "engram_pad_token_id": 2}

    def meta(self, **over):
        p = "deepseek41.engram."
        m = {"deepseek41.config": json.dumps({"model_type": "deepseek_v41", "text_config": self.TEXT}),
             p + "encoding": "e4m3_e8m0_32_row264", p + "layer_ids": [1], p + "rows": [97 + 101 + 103 + 107],
             p + "primes": [97, 101, 103, 107], p + "multipliers": [76632096046245, 4839876093313, 35959672319349],
             p + "token_map": [0, 1, 5, 3]}
        m.update({p + k: v for k, v in over.items()})
        return m

    def test_config_and_sidecar(self):
        import tools.gguf_import as gi
        tensors = {f"blk.{b}.attn_q_a.weight": {} for b in range(2)}
        cfg, layers = gi.deepseek41_config(self.meta(), tensors)
        self.assertEqual((layers, cfg["model_type"], cfg["text_config"]), (2, "deepseek_v41", self.TEXT))
        e = gi.deepseek41_engram(self.meta(), cfg)
        self.assertEqual(e["primes"], [[[97, 101], [103, 107]]])
        self.assertEqual(e["offsets"], [[0, 97, 198, 301]])
        self.assertEqual(e["multipliers"], [["76632096046245", "4839876093313", "35959672319349"]])   # past a double's 53 bits: strings
        self.assertEqual((e["pad_id"], e["head_dim"], e["num_embeddings"]), (5, 32, [408]))   # the pad token's compressed id

    def test_inconsistent_metadata_is_refused(self):
        import tools.gguf_import as gi
        cfg = json.loads(self.meta()["deepseek41.config"])
        for over in ({"layer_ids": [0]}, {"encoding": "e4m3_row256"}, {"rows": [400]}, {"primes": [97, 101, 103]}):
            with self.assertRaises(SystemExit, msg=over):
                gi.deepseek41_engram(self.meta(**over), cfg)
        with self.assertRaises(SystemExit):   # a block short of the config's layers
            gi.deepseek41_config(self.meta(), {"blk.0.attn_q_a.weight": {}})

    def test_planner_keeps_the_tables_on_disk(self):
        from family_registry import _dsv41_resident_inventory as resident
        self.assertEqual(resident("blk.1.engram_embd.weight", 10 ** 11, {}), 0)          # a GGUF's table
        self.assertEqual(resident("layers.1.engram.embed.weight", 10 ** 11, {}), 0)      # the checkpoint's
        self.assertEqual(resident("blk.1.engram_kv.weight", 1000, {}), 1000)             # its projection is resident


V41 = HERE / ("deepseek_v41.exe" if sys.platform == "win32" else "deepseek_v41")


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
@unittest.skipUnless(V41.exists(), "deepseek_v41 is not built")
class DeepSeek41EngramMXFP8(unittest.TestCase):
    """unsloth's DeepSeek V4.1 UD-IQ3_S, UD-Q3_K_XL, UD-Q4_K_XL and UD-Q8_K_XL keep the Engram table
    as ggml type 43 (MXFP8: an E8M0 exponent, 32 E4M3 values a block, the checkpoint's encoding),
    which no reader took: the import and the engine stopped. The tiny model with its table as MXFP8
    and as Q8_0 holding the same values: the import takes both, and the engine's tokens and last
    logits are the same bits."""
    def test_the_table_as_mxfp8_is_the_table_as_q8_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp); got = {}
            for t in ("Q8_0", "MXFP8"):
                gg, out = d / f"ds41-{t}.gguf", d / t
                write_deepseek41(gg, np.random.default_rng(3), engram=t)
                p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(gg), str(out)],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(p.returncode, 0, p.stdout.decode())
                (out / "ref.json").write_text(json.dumps({"prompt_ids": [5, 6, 7, 8, 20, 21, 22, 23, 30, 31, 32, 33],
                                                          "output_ids": [0] * 8}))
                e = dict(os.environ, SNAP=str(out), GQ_EXACT="1", V41_DSPARK="0", OMP_NUM_THREADS="2", COLI_CUDA="0",
                         COLI_VULKAN="0", USAGE_SAVE="0", DUMP=str(d / f"{t}.logits"))
                r = subprocess.run([str(V41), "8", str(out / "ref.json")], env=e, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, timeout=600)
                self.assertNotIn(b"no row reader", r.stderr)
                self.assertTrue(r.stdout.strip(), r.stderr.decode()[-2000:])
                got[t] = (r.stdout, (d / f"{t}.logits").read_bytes() if (d / f"{t}.logits").exists() else None)
            self.assertEqual(got["MXFP8"][0], got["Q8_0"][0], "the tokens differ")
            self.assertEqual(got["MXFP8"][1], got["Q8_0"][1], "the last logits differ")


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
class DeepSeek41DSparkHead(unittest.TestCase):
    """The published files' DSpark head, a dflash GGUF: --mtp links it (checked against the
    model's keys, named in gguf.json); one next to the model is only named, since its
    drafts measured slower on UD-IQ1_S."""
    def test_the_head_next_to_the_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_deepseek41(d / "ds41.gguf", np.random.default_rng(3))
            head = d / "dspark-ds41-Q8_0.gguf"
            write_dflash(head, np.random.default_rng(4))
            for flag, want in ((["--mtp", str(head)], True), ([], False)):
                out = d / ("dir" if want else "plain")
                p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(d / "ds41.gguf"), str(out), *flag],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(p.returncode, 0, p.stdout.decode())
                link = json.loads((out / "gguf.json").read_text())
                text = json.loads((out / "config.json").read_text())["text_config"]
                if not want:
                    self.assertNotIn("dspark", link); self.assertNotIn("n_mtp_layers", text)
                    self.assertIn(f"none linked; {head} is this model's, --mtp links it", p.stdout.decode())
                    continue
                self.assertEqual(Path(link["dspark"]), (d / "dspark-ds41-Q8_0.gguf").resolve())
                self.assertEqual({k: v for k, v in text.items() if k == "n_mtp_layers" or k.startswith("dspark_")},
                                 {"n_mtp_layers": 2, "dspark_block_size": 3, "dspark_noise_token_id": 7,
                                  "dspark_target_layer_ids": [3, 4, 5], "dspark_markov_rank": 32,
                                  "dspark_n_routed_experts": 4, "dspark_n_activated_experts": 2})

    def test_a_head_of_another_model_is_passed_over(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_deepseek41(d / "ds41.gguf", np.random.default_rng(3))
            other = d / "dspark-other-Q8_0.gguf"
            write_dflash(other, np.random.default_rng(4), targets=(2, 4, 5))
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(d / "ds41.gguf"), str(d / "out")],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(p.returncode, 0, p.stdout.decode())
            self.assertIn("DSpark head: none found", p.stdout.decode())   # not named: not this model's
            p = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(d / "ds41.gguf"), str(d / "out2"),
                                "--mtp", str(other)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("its target layers are not the model's", p.stdout.decode())


class DeepSeek41PublishedConfig(unittest.TestCase):
    """The published deepseek41 GGUFs (K-quant and IQ types): no deepseek41.config, so the
    checkpoint's text_config from the keys, and the sidecar from the ple keys, whose head offsets
    run over every table in one tensor (per_layer_token_embd); the planner keeps it on disk."""
    P = "deepseek41."

    def meta(self, **over):
        p = self.P
        m = {p + k: v for k, v in {
            "block_count": 2, "context_length": 1048576, "embedding_length": 256, "attention.head_count": 4,
            "attention.head_count_kv": 1, "attention.key_length": 64, "rope.dimension_count": 16,
            "attention.q_lora_rank": 32, "attention.output_lora_rank": 32, "attention.output_group_count": 2,
            "attention.layer_norm_rms_epsilon": 1e-20, "expert_count": 8, "expert_used_count": 2,
            "expert_feed_forward_length": 64, "expert_shared_count": 1, "expert_weights_scale": 1.5,
            "expert_weights_norm": True, "expert_gating_func": 4, "swiglu_clamp_exp": [10.0, 10.0],
            "attention.sliding_window": 128, "attention.compress_ratios": [0, 2, 0], "attention.compress_rope_freq_base": 160000.0,
            "attention.kv_source_layers": [1], "attention.indexer.source_layers": [1],
            "attention.indexer.head_count": 2, "attention.indexer.key_length": 32, "attention.indexer.top_k": 16,
            "attention.indexer.candidate_source_layer": 1, "attention.indexer.candidate_top_k_blocks": 4,
            "attention.indexer.candidate_block_size": 8, "hyper_connection.count": 4,
            "hyper_connection.sinkhorn_iterations": 20, "hyper_connection.epsilon": 1e-6,
            "rope.scaling.type": "yarn", "rope.scaling.factor": 16.0, "rope.scaling.original_context_length": 65536,
            "ple.layers": [0, 1], "ple.ngram_size": 3, "ple.heads_per_ngram": 2, "embedding_length_per_layer_input": 32,
            "ple.head_vocab_sizes": [97, 101, 103, 107, 109, 113, 127, 131],
            "ple.head_offsets": [0, 97, 198, 301, 408, 517, 630, 757],
            "ple.layer_multipliers": [76632096046245, 4839876093313, 35959672319349, 73987337458391, 67716810739261, 51510806800915],
            "engram.pad_token_id": 2, "engram.token_map": [0, 1, 5, 3]}.items()}
        m.update({p + k: v for k, v in over.items()})
        return m

    TENSORS = {"token_embd.weight": {"dims": [256, 1000]}, "output.weight": {"dims": [256, 1000]},
               **{f"blk.{b}.attn_q_a.weight": {} for b in range(2)}}

    def test_config_and_sidecar(self):
        import tools.gguf_import as gi
        cfg, layers = gi.deepseek41_config(self.meta(), self.TENSORS)
        t = cfg["text_config"]
        self.assertEqual((layers, cfg["model_type"], t["num_hidden_layers"], t["vocab_size"]), (2, "deepseek_v41", 2, 1000))
        self.assertEqual((t["hidden_size"], t["head_dim"], t["qk_rope_head_dim"], t["o_groups"], t["o_lora_rank"]), (256, 64, 16, 2, 32))
        self.assertEqual((t["n_routed_experts"], t["num_experts_per_tok"], t["routed_scaling_factor"], t["swiglu_limit"]), (8, 2, 1.5, 10.0))
        self.assertEqual((t["kv_source_layer_ids"], t["index_source_layer_ids"], t["candidate_source_layer_id"]), ([1], [1], 1))
        self.assertEqual((t["rms_norm_eps"], t["hc_mult"], t["compress_ratios"]), (1e-20, 4, [0, 2, 0]))
        self.assertEqual(t["rope_scaling"]["factor"], 16.0)
        self.assertEqual((t["engram_layer_ids"], t["engram_max_ngram_size"], t["engram_n_heads"], t["engram_head_dim"]), ([0, 1], 3, 2, 32))
        e = gi.deepseek41_engram(self.meta(), cfg)
        self.assertEqual(e["primes"], [[[97, 101], [103, 107]], [[109, 113], [127, 131]]])
        self.assertEqual(e["offsets"], [[0, 97, 198, 301], [408, 517, 630, 757]])   # the one tensor's rows
        self.assertEqual(e["num_embeddings"], [408, 480])
        self.assertEqual(e["multipliers"], [["76632096046245", "4839876093313", "35959672319349"],
                                            ["73987337458391", "67716810739261", "51510806800915"]])
        self.assertEqual(e["pad_id"], 5)

    def test_inconsistent_metadata_is_refused(self):
        import tools.gguf_import as gi
        cfg, _ = gi.deepseek41_config(self.meta(), self.TENSORS)
        for over in ({"ple.head_offsets": [0, 97, 198, 301, 408, 517, 630, 758]}, {"ple.head_vocab_sizes": [97, 101, 103]},
                     {"ple.layer_multipliers": [1, 3, 5]}):
            with self.assertRaises(SystemExit, msg=over):
                gi.deepseek41_engram(self.meta(**over), cfg)
        with self.assertRaises(SystemExit):
            gi.deepseek41_config(self.meta(expert_gating_func=1), self.TENSORS)

    def test_planner_keeps_the_table_on_disk(self):
        from family_registry import _dsv41_resident_inventory as resident
        self.assertEqual(resident("per_layer_token_embd.weight", 10 ** 11, {}), 0)
        self.assertEqual(resident("engram.embed.weight", 10 ** 11, {}), 0)
        self.assertEqual(resident("blk.1.engram_gate.weight", 1000, {}), 1000)


class OlmoeConfig(unittest.TestCase):
    """llama.cpp's olmoe as the olmoe engine's config.json, from the metadata llama.cpp's
    converter writes for OLMoE-1B-7B: no norm_topk_prob in the file, so false, as the official
    checkpoints have it and as llama.cpp computes them."""
    META = {"olmoe.block_count": 16, "olmoe.context_length": 4096, "olmoe.embedding_length": 2048,
            "olmoe.feed_forward_length": 1024, "olmoe.attention.head_count": 16,
            "olmoe.attention.head_count_kv": 16, "olmoe.rope.freq_base": 10000.0,
            "olmoe.attention.layer_norm_rms_epsilon": 1e-5, "olmoe.expert_count": 64,
            "olmoe.expert_used_count": 8, "tokenizer.ggml.eos_token_id": 50279}

    def test_1b_7b_metadata(self):
        import tools.gguf_import as gi
        tensors = {"token_embd.weight": {"dims": [2048, 50304]}, "output.weight": {"dims": [2048, 50304]}}
        cfg, layers = gi.olmoe_config(self.META, tensors)
        self.assertEqual((layers, cfg["model_type"], cfg["vocab_size"], cfg["tie_word_embeddings"]), (16, "olmoe", 50304, False))
        self.assertEqual((cfg["num_experts"], cfg["num_experts_per_tok"], cfg["intermediate_size"]), (64, 8, 1024))
        self.assertIs(cfg["norm_topk_prob"], False)
        cfg, _ = gi.olmoe_config({**self.META, "olmoe.expert_weights_norm": True}, tensors)
        self.assertIs(cfg["norm_topk_prob"], True)
        with self.assertRaises(SystemExit):
            gi.olmoe_config({k: v for k, v in self.META.items() if k != "olmoe.expert_count"}, tensors)


class Qwen4ExpLayers(unittest.TestCase):
    """Which layers attend, from either way a qwen4exp GGUF says it: unsloth's Qwen3.8-Flash-Next
    files give full_attention_interval (no attention.recurrent_layers), newer llama.cpp
    writes recurrent_layers; compress_ratios, when not all 0, must agree."""
    def meta(self, **extra):
        p = "qwen4exp."
        m = {p + k: v for k, v in {
            "block_count": 8, "embedding_length": 2560, "attention.head_count": 24, "attention.head_count_kv": 2,
            "attention.key_length": 256, "rope.dimension_count": 64, "expert_count": 512, "expert_used_count": 10,
            "expert_feed_forward_length": 640, "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 16,
            "ssm.time_step_rank": 48, "ssm.inner_size": 6144, "hyper_connection.count": 4,
            "hyper_connection.low_rank": 320, "attention.indexer.head_count": 4, "attention.indexer.key_length": 128,
            "attention.indexer.top_k": 2048, "ple.layers": [1], "ple.ngram_size": 3, "ple.heads_per_ngram": 8,
            "ple.conv_kernel": 4, "embedding_length_per_layer_input": 160}.items()}
        m.update({p + k: v for k, v in extra.items()})
        return m

    def config(self, meta):
        import tools.gguf_import as gi
        tensors = {"token_embd.weight": {"dims": [2560, 248320]},
                   **{f"blk.{i}.indexer.k_proj.weight": {"dims": [2560, 128]} for i in range(8)}}
        return gi.qwen4exp_config(meta, tensors)[0]

    def test_interval_and_recurrent_layers_agree(self):
        ratios = [0, 0, 0, 4, 0, 0, 0, 4]
        old = self.config(self.meta(full_attention_interval=4, **{"attention.compress_ratios": ratios}))
        new = self.config(self.meta(**{"attention.recurrent_layers": [1, 1, 1, 0, 1, 1, 1, 0],
                                       "attention.compress_ratios": ratios}))
        self.assertEqual(old["layer_types"], ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"])
        self.assertEqual(old, new)
        self.assertEqual(old["indexer_compress_ratio"], 4)

    def test_contradicting_metadata_is_refused(self):
        with self.assertRaises(SystemExit):
            self.config(self.meta(full_attention_interval=4, **{"attention.compress_ratios": [0, 0, 4, 0, 0, 0, 4, 0]}))


if __name__ == "__main__":
    unittest.main()
