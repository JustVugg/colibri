#!/usr/bin/env python3
"""A tiny Amazon Ergo checkpoint, laid out exactly as the release is.

The released checkpoint (Amazon-FMR/Ergo) is not in the Hugging Face naming:
its tensors keep Amazon's own names (`layers.N.attention.wqkv.weight`,
`layers.N.feed_forward.up_proj`, ...), its routed experts are MXFP4 stacked
per layer ([E, out, in/2] e2m1 nibbles + [E, out, in/32] e8m0 scales), and
the router and the shared expert are stored (in_features, out_features).
transformers reads it through the renames and transposes of
conversion_mapping.py ("ergo"); ergo.c reads it as it is. This fixture is
written the same way so a wrong reading of any of it fails the oracle.

What the tiny model exercises, each as small as it can be while staying a
real case:
  - layer 0 dense (relu^2 MLP), the rest MoE
  - sliding-window layers (window 8, interleaved RoPE) and one global layer
    (every 4th, no position embedding), with prompts longer than the window
  - GQA (4 query heads, 2 KV heads) with per-head q/k RMSNorm
  - sigmoid routing with a correction bias that picks but does not weigh,
    top-3 of 8, renormalised and scaled by 2*sqrt(2)
  - two-matrix relu^2 experts, each route RMS-normalised by its own expert's
    scale before the weighted sum; a shared expert with its own norm
  - sandwich norms and the learned residual gates
  - several shards with an index, as the release has

Deterministic (numpy, a fixed seed): the same bytes on every machine.
"""

import argparse
import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np

CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "vocab_size": 512,
    "hidden_size": 64,
    "num_hidden_layers": 5,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "first_dense_intermediate_size": 128,
    "num_dense_blocks": 1,
    "moe_intermediate_size": 64,
    "intermediate_size": 64,
    "shared_intermediate_size": 96,
    "num_experts": 8,
    "num_experts_per_tok": 3,
    "moe_routed_scaling_factor": 2 * math.sqrt(2),
    "moe_routing_method": "sigmoid_topk",
    "moe_load_balance_strategy": "deepseek",
    "moe_expert_output_rms_norm": True,
    "moe_latent_size": 0,
    "local_attention_window": 8,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-12,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "quantization_config": {"quant_method": "mxfp4"},
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
}

ST_DTYPE = {np.float32: "F32", np.uint16: "BF16", np.uint8: "U8"}


def bf16_bits(x):
    """float32 -> bf16 bits, round to nearest even (what torch does)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def mxfp4(rng, shape_out_in, scale_lo, scale_hi):
    """Random MXFP4 [*, O, I]: nibbles and e8m0 exponents drawn directly, so the
    values ARE the codes (nothing to round). Returns (packed, scales)."""
    *lead, O, I = shape_out_in
    nib = rng.integers(0, 16, size=(*lead, O, I), dtype=np.uint8)
    packed = (nib[..., 0::2] | (nib[..., 1::2] << 4)).astype(np.uint8)
    scales = rng.integers(scale_lo, scale_hi + 1, size=(*lead, O, I // 32), dtype=np.uint8)
    return packed, scales


def write_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        data = arr.tobytes()
        header[name] = {"dtype": ST_DTYPE[arr.dtype.type], "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    header["__metadata__"] = {"format": "pt"}
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for data in blobs:
            f.write(data)


def build(rng):
    c = CONFIG
    H, V, L = c["hidden_size"], c["vocab_size"], c["num_hidden_layers"]
    nh, kvh, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    F, MI, S = c["first_dense_intermediate_size"], c["moe_intermediate_size"], c["shared_intermediate_size"]
    E = c["num_experts"]

    def dense(o, i, std):
        return bf16_bits(rng.normal(0, std, size=(o, i)).astype(np.float32))

    def norm_w(n):
        return (1.0 + rng.normal(0, 0.2, size=n)).astype(np.float32)

    shards = [{}, {}, {}]
    shards[0]["tok_embeddings.weight"] = rng.normal(0, 1.0, size=(V, H)).astype(np.float32)
    shards[0]["norm.weight"] = norm_w(H)
    shards[0]["output.weight"] = dense(V, H, 0.1)
    for li in range(L):
        t = shards[1 + (li >= 2)]
        p = f"layers.{li}."
        t[p + "attention.wqkv.weight"] = dense((nh + 2 * kvh) * hd, H, 0.15)
        t[p + "attention.wo.weight"] = dense(H, nh * hd, 0.15)
        t[p + "attention.q_norm.weight"] = norm_w(hd)
        t[p + "attention.k_norm.weight"] = norm_w(hd)
        for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
            t[p + n + ".weight"] = norm_w(H)
        # the residual gates: around zero, both signs, as a trained model's spread
        t[p + "post_attention_residual.scale"] = rng.normal(0, 1.0, size=H).astype(np.float32)
        t[p + "post_ffn_residual.scale"] = rng.normal(0, 1.0, size=H).astype(np.float32)
        ff = p + "feed_forward."
        if li < c["num_dense_blocks"]:
            t[ff + "up.weight"] = dense(F, H, 0.15)
            t[ff + "down.weight"] = dense(H, F, 0.1)
            continue
        # router stored (in, out) = [H, E]; a bias big enough to change picks
        t[ff + "gate_kernel"] = dense(H, E, 0.3).copy()
        t[ff + "router_bias"] = rng.normal(0, 0.3, size=E).astype(np.float32)
        up, up_s = mxfp4(rng, (E, MI, H), 120, 124)
        down, down_s = mxfp4(rng, (E, H, MI), 120, 124)
        t[ff + "up_proj"], t[ff + "up_proj_scale"] = up, up_s
        t[ff + "down_proj"], t[ff + "down_proj_scale"] = down, down_s
        t[ff + "expert_output_norm.scale"] = (1.0 + rng.normal(0, 0.3, size=(E, H))).astype(np.float32)
        # shared expert stored (in, out): up [H, S], down [S, H]
        t[ff + "shared_up_proj"] = dense(H, S, 0.15)
        t[ff + "shared_down_proj"] = dense(S, H, 0.1)
        t[ff + "shared_expert_output_norm.scale"] = norm_w(H)
    return shards


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output", default="ergo_tiny")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()
    out = Path(args.output)
    keep = {}
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists (use --force)")
        for name in ("ref.json",):   # the committed oracle survives a regeneration
            if (out / name).exists():
                keep[name] = (out / name).read_bytes()
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cfg = dict(CONFIG)
    cfg["layer_types"] = ["sliding_attention" if (i + 1) % cfg["global_attention_every_n_layers"]
                          else "full_attention" for i in range(cfg["num_hidden_layers"])]
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    shards = build(np.random.default_rng(args.seed))
    weight_map, total = {}, 0
    for i, tensors in enumerate(shards):
        fname = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        write_safetensors(out / fname, tensors)
        for name, arr in tensors.items():
            weight_map[name] = fname
            total += arr.nbytes
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2, sort_keys=True) + "\n")
    for name, data in keep.items():
        (out / name).write_bytes(data)
    print(f"wrote {out} ({len(weight_map)} tensors, {total} bytes)")


if __name__ == "__main__":
    main()
