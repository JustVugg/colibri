#!/usr/bin/env python3
"""Generate the tiny Amazon Ergo checkpoint used by tests/ergo_tiny_harness.py.

numpy-only and deterministic: CI regenerates the shards from SEED and
byte-identical weights come out on every platform.  The reference tokens in
ref.json are NOT produced here: they come from transformers' own Ergo code
(tools/make_ergo_ref.py, run offline once, the modeling file pinned by
SHA-256), so the engine and its oracle never share an author.

The fixture stores every tensor the way the released MXFP4 checkpoint
(Amazon-FMR/Ergo) does, names, dtypes, layouts and file order, because the
storage is where a reading of Ergo goes wrong while a float reference still
agrees:

  - the routed experts of a layer are ONE tensor per projection, MXFP4 g32:
    feed_forward.up_proj U8 [E, moe_inter, hidden/2] with up_proj_scale U8
    [E, moe_inter, hidden/32], down_proj U8 [E, hidden, moe_inter/2] with
    down_proj_scale; rows are outputs, the low nibble is the even input, one
    e8m0 byte per 32 inputs (checked on the release against Ergo-bf16);
  - the router (gate_kernel) and the shared expert (shared_up_proj,
    shared_down_proj) are stored (in, out), transposed from nn.Linear;
  - wqkv is fused [Q | K | V] by rows, wo, the dense layer-0 MLP and the head
    BF16; the embedding, the norms, the residual gates' scales, the per-expert
    output norms and the router bias F32;
  - a layer's tensors in the release's (alphabetical) order, one layer a shard
    after the first shard's embedding, final norm and head.

The geometry crosses every path of ergo.c: sliding-window layers with RoPE
(interleaved pairs) and a global layer with none (every 4th, as released), a
window of 8 that every case outgrows, GQA 4/2, the dense layer 0, MoE layers
with the shared expert, the per-expert output norm and the routed scale.

No tokenizer on purpose: without one the engine prints raw generated token
ids on stdout, which is what the token-exact test parses.  Greedy determinism
is engineered, then verified by make_ergo_ref.py: the head is random at a
large scale (wide top-2 gaps), the router's top-k boundary is checked for
near-ties at every token and layer, and the layers are checked to matter.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

SEED = 20261207

VOCAB = 320
HIDDEN = 256
LAYERS = 4
GLOBAL_EVERY = 4                    # layer 3 global (no RoPE), 0-2 sliding
DENSE_BLOCKS = 1
DENSE_INTER = 256
HEADS = 4
KV_HEADS = 2
HEAD_DIM = HIDDEN // HEADS          # modeling_ergo takes hidden / heads
EXPERTS = 16
TOPK = 4
MOE_INTER = 64                      # MXFP4 needs multiples of 32
SHARED_INTER = 128
WINDOW = 8
SCALE = 2.0                         # moe_routed_scaling_factor (sqrt(top-k) on the release)
EOS_ID = 1
EMBED_S = 0.05
LM_S = 8.0                          # head scale
GATE_A = 0.25                       # router amplitude: top-k boundaries clear float noise
EXP_LO, EXP_HI = 121, 126           # MXFP4 e8m0 exponent range

CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "bos_token_id": 2,
    "eos_token_id": EOS_ID,
    "pad_token_id": 0,
    "vocab_size": VOCAB,
    "hidden_size": HIDDEN,
    "head_dim": HEAD_DIM,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS,
    "num_key_value_heads": KV_HEADS,
    "num_dense_blocks": DENSE_BLOCKS,
    "first_dense_intermediate_size": DENSE_INTER,
    "intermediate_size": MOE_INTER,
    "moe_intermediate_size": MOE_INTER,
    "shared_intermediate_size": SHARED_INTER,
    "num_experts": EXPERTS,
    "num_experts_per_tok": TOPK,
    "moe_routed_scaling_factor": SCALE,
    "moe_routing_method": "sigmoid_topk",
    "moe_expert_output_rms_norm": True,
    "moe_latent_size": 0,
    "moe_load_balance_strategy": "deepseek",
    "global_attention_every_n_layers": GLOBAL_EVERY,
    "global_attention_scale": None,
    "local_attention_window": WINDOW,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-12,
    "max_position_embeddings": 4096,
    "model_flavor": "55b",
    "source_tp_size": 1,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "quantization_config": {"quant_method": "mxfp4"},
}


def bf16_bits(x):
    """f32 -> bf16 bit patterns, round to nearest even."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = ((bits >> 16) & 1) + np.uint32(0x7FFF)
    return ((bits + rounding) >> 16).astype(np.uint16)


class BF16(np.ndarray):
    """uint16 bit patterns tagged for the writer as BF16."""


def tag(arr, cls):
    return np.ascontiguousarray(arr).view(cls)


def st_dtype(arr):
    if isinstance(arr, BF16):
        return "BF16"
    return {np.dtype("float32"): "F32", np.dtype("uint8"): "U8"}[arr.dtype]


def build_tensors(rng):
    """Every weight of the tiny model as {shard index: {name: array}}, each
    shard's tensors in the release's order."""
    shards = {}

    def normal(*shape, s=0.02):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def bf16(x):
        return tag(bf16_bits(x), BF16)

    def norm_weight(n):
        return 1.0 + normal(n, s=0.1)

    def mxfp4(experts, rows, cols):
        """One layer's packed MXFP4 projection, every expert.  All 16 e2m1
        codes are finite; exponents stay near 127, never 0xFF."""
        packed = rng.integers(0, 256, size=(experts, rows, cols // 2), dtype=np.uint8)
        scale = rng.integers(EXP_LO, EXP_HI, size=(experts, rows, cols // 32), dtype=np.uint8)
        return packed, scale

    # A random head at a large scale: logits spread over ~LM_S * 16, so the
    # top-2 gap clears float noise by orders of magnitude, while the choice
    # still depends on the whole residual stream (make_ergo_ref.py checks that
    # the layers change the argmax).  EOS is a zero row: never the argmax, so a
    # fixed-length run detects early truncation.
    lm_head = normal(VOCAB, HIDDEN, s=LM_S)
    lm_head[EOS_ID] = 0.0
    shards[0] = {
        "norm.weight": norm_weight(HIDDEN),
        "output.weight": bf16(lm_head),
        "tok_embeddings.weight": normal(VOCAB, HIDDEN, s=EMBED_S),
    }
    for i in range(LAYERS):
        p = f"layers.{i}."
        t = {}
        t[p + "attention.k_norm.weight"] = norm_weight(HEAD_DIM)
        t[p + "attention.q_norm.weight"] = norm_weight(HEAD_DIM)
        t[p + "attention.wo.weight"] = bf16(normal(HIDDEN, HEADS * HEAD_DIM, s=0.05))
        t[p + "attention.wqkv.weight"] = bf16(normal((HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN, s=0.08))
        t[p + "attention_norm.weight"] = norm_weight(HIDDEN)
        if i < DENSE_BLOCKS:
            t[p + "feed_forward.down.weight"] = bf16(normal(HIDDEN, DENSE_INTER, s=0.05))
            t[p + "feed_forward.up.weight"] = bf16(normal(DENSE_INTER, HIDDEN, s=0.08))
        else:
            down, down_s = mxfp4(EXPERTS, HIDDEN, MOE_INTER)
            up, up_s = mxfp4(EXPERTS, MOE_INTER, HIDDEN)
            # closed-form router, stored (in, out): wide, stable expert
            # preferences per hidden direction, so top-k selection cannot ride
            # a near-tie
            gate = GATE_A * np.sin(np.arange(EXPERTS * HIDDEN, dtype=np.float32)
                                 * 0.013 + 0.7 * i).reshape(EXPERTS, HIDDEN)
            t[p + "feed_forward.down_proj"] = down
            t[p + "feed_forward.down_proj_scale"] = down_s
            t[p + "feed_forward.expert_output_norm.scale"] = 1.0 + normal(EXPERTS, HIDDEN, s=0.1)
            t[p + "feed_forward.gate_kernel"] = bf16(gate.T)
            t[p + "feed_forward.router_bias"] = np.linspace(-0.02, 0.02, EXPERTS, dtype=np.float32)
            t[p + "feed_forward.shared_down_proj"] = bf16(normal(HIDDEN, SHARED_INTER, s=0.05).T)
            t[p + "feed_forward.shared_expert_output_norm.scale"] = norm_weight(HIDDEN)
            t[p + "feed_forward.shared_up_proj"] = bf16(normal(SHARED_INTER, HIDDEN, s=0.08).T)
            t[p + "feed_forward.up_proj"] = up
            t[p + "feed_forward.up_proj_scale"] = up_s
        t[p + "ffn_norm.weight"] = norm_weight(HIDDEN)
        t[p + "post_attention_norm.weight"] = norm_weight(HIDDEN)
        t[p + "post_attention_residual.scale"] = normal(HIDDEN, s=1.0)
        t[p + "post_ffn_norm.weight"] = norm_weight(HIDDEN)
        t[p + "post_ffn_residual.scale"] = normal(HIDDEN, s=1.0)
        shards[1 + i] = t
    return shards


def write_safetensors(path, tensors):
    """Hand-rolled writer: keeps insertion order (the safetensors library
    reorders), the release's order within a shard."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, arr in tensors.items():
        header[name] = {"dtype": st_dtype(arr), "shape": list(arr.shape),
                        "data_offsets": [offset, offset + arr.nbytes]}
        offset += arr.nbytes
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for arr in tensors.values():
            fh.write(np.ascontiguousarray(arr).view(np.uint8).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="./ergo_tiny")
    parser.add_argument("--force", action="store_true", help="overwrite existing shards")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    count = 1 + LAYERS
    names = [f"model-{i + 1:05d}-of-{count:05d}.safetensors" for i in range(count)]
    if any((out / s).exists() for s in names) and not args.force:
        print(f"{out} already has shards; use --force to regenerate", file=sys.stderr)
        return 1

    shards = build_tensors(np.random.default_rng(SEED))
    weight_map, total = {}, 0
    for i, name in enumerate(names):
        write_safetensors(out / name, shards[i])
        weight_map.update({n: name for n in shards[i]})
        total += sum(a.nbytes for a in shards[i].values())
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))},
        indent=1) + "\n")
    (out / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
    print(f"{out}: {len(weight_map)} tensors, {total / 1e6:.2f} MB in {count} shards, "
          f"{LAYERS} layers (global every {GLOBAL_EVERY}, window {WINDOW}), "
          f"{EXPERTS} experts top-{TOPK}, seed {SEED}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
