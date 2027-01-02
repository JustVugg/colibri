#!/usr/bin/env python3
"""A tiny Muse Glimmer (meta-models/Muse-Glimmer-1.5, GGUF arch "muse-glimmer") with random
weights, as a muse-glimmer GGUF with the tensor names and keys of the published files
(unsloth/Muse-Glimmer-1.5-30B-GGUF), for the importer and — later — the engine test.

The model, from the engine's own reading of the published header (c/muse_glimmer.c):

1. the token embedding, then per layer: a pre-norm (RMSNorm with a weight) around the
   attention and another around the FFN, each followed by a post-norm (post_norm_eps);
2. attention: q, k and v projections, a per-head RMSNorm on every q and k head, RoPE on the
   sliding-window layers only (the global ones carry theta 0 through layer_rope_theta), a
   window of sliding_window rows (its own included) on the sliding layers, then an RMSNorm
   without a weight on every head's output, times sigmoid(gate_proj(the attention's input)),
   then o_proj;
3. the feed-forward branch: a SwiGLU (gate, up, down) of the pre-normed input;
4. the final RMSNorm with a plain weight, lm_head, the logits capped at
   final_logit_softcapping * tanh(x / final_logit_softcapping) and then times logit_scale.

The GGUF holds what the published files hold: the muse-glimmer.* namespace (never llama.*),
the 14 per-block tensors under "blk.%d." (the same names in every block), the norms in F32,
and the sliding-window pattern as an array of bools — one sliding layer and one global layer
here, at toy depth. The QK-norms are stored as ones (the engine applies qk_scale_factor
itself; it is not a header key), the other norms around 1, the matrices small random.

    python3 tools/make_muse_glimmer_tiny.py --out muse_glimmer_tiny
"""
import argparse
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:   # pragma: no cover
    sys.exit(f"Missing deps: {exc}. Run: pip install numpy")


def _gguf_bytes(kv, tensors, alignment=32):
    """A GGUF v3 file: kv is [(key, type, value)], tensors [(name, ggml_type, dims, payload)];
    dims in ggml order (the row length first). Written here so the fixture needs no package
    (the same shape as make_flint_tiny's, which exits without torch)."""

    def string(text):
        data = text.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    def value(vt, v):
        if vt == 8:
            return string(v)
        if vt == 7:
            return b"\x01" if v else b"\x00"
        if vt == 9:
            et, items = v
            return struct.pack("<IQ", et, len(items)) + b"".join(value(et, item) for item in items)
        return struct.pack({4: "<I", 5: "<i", 6: "<f"}[vt], v)

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, vt, v in kv:
        out += string(key) + struct.pack("<I", vt) + value(vt, v)
    align = lambda n: (n + alignment - 1) // alignment * alignment
    info, offset = b"", 0
    for name, gtype, dims, payload in tensors:
        info += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        info += struct.pack("<IQ", gtype, offset)
        offset = align(offset + len(payload))
    out += info
    out += b"\x00" * (align(len(out)) - len(out))
    for _name, _gtype, _dims, payload in tensors:
        out += payload + b"\x00" * (align(len(payload)) - len(payload))
    return out


def tiny_config(vocab=100, hidden=64, layers=2, heads=4, kv_heads=2, head_dim=32, inter=128, window=8):
    """The toy geometry: 2 layers, 1 sliding + 1 global, the published model's own scalars."""
    return {
        "vocab_size": vocab, "hidden_size": hidden, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kv_heads, "head_dim": head_dim,
        "intermediate_size": inter, "sliding_window": window,
        # alternating sliding and global (2 layers: [True, False]): RoPE on the sliding
        # layer only, theta 0 on the global one
        "sliding_window_pattern": [i % 2 == 0 for i in range(layers)],
        "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
        "rope_theta": 500000.0, "final_logit_softcapping": 20.0,
        "logit_scale": 0.19611613, "context_length": 4096,
        "bos_token_id": 1, "eos_token_id": vocab - 1,
    }


def random_weights(cfg, seed):
    """The tensors as the GGUF holds them: matrices small random, the norms around 1, the
    QK-norms ones (the engine's qk_scale_factor is not a header key)."""
    g = np.random.default_rng(seed)
    D, V, H, KV, hd = cfg["hidden_size"], cfg["vocab_size"], cfg["num_attention_heads"], \
        cfg["num_key_value_heads"], cfg["head_dim"]
    F = cfg["intermediate_size"]

    def r(*shape, std=0.15):
        return (g.standard_normal(shape) * std).astype(np.float32)

    def norm(n):   # around 1: the published Muse-Glimmer GGUF stores the per-layer norms
        # as PLAIN weights (verified against Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf:
        # blk.0.attn_norm mean 0.946, ffn_norm mean 1.201, post_attention_norm mean
        # 0.527, post_ffw_norm mean 0.688 - all clustered around 1, no +1 shift), so
        # the engine applies them unadjusted and the fixture matches that convention.
        return (1.0 + 0.2 * g.standard_normal(n)).astype(np.float32)

    w = {"token_embd.weight": r(V, D, std=1.0), "output_norm.weight": r(D, std=1.0),
         "output.weight": r(V, D, std=0.3)}
    for i in range(cfg["num_hidden_layers"]):
        p = f"blk.{i}."
        w[p + "attn_norm.weight"] = norm(D)
        w[p + "post_attention_norm.weight"] = norm(D)
        w[p + "post_ffw_norm.weight"] = norm(D)
        w[p + "ffn_norm.weight"] = norm(D)
        w[p + "attn_q.weight"] = r(H * hd, D)
        w[p + "attn_k.weight"] = r(KV * hd, D)
        w[p + "attn_v.weight"] = r(KV * hd, D)
        w[p + "attn_gate.weight"] = r(H * hd, D, std=0.3)
        w[p + "attn_output.weight"] = r(D, H * hd)
        w[p + "attn_q_norm.weight"] = np.ones(hd, dtype=np.float32)
        w[p + "attn_k_norm.weight"] = np.ones(hd, dtype=np.float32)
        w[p + "ffn_gate.weight"] = r(F, D)
        w[p + "ffn_up.weight"] = r(F, D)
        w[p + "ffn_down.weight"] = r(D, F)
    return w


def write_gguf(path, cfg, w):
    """The weights as the published muse-glimmer GGUFs have them: names, keys, everything
    F32. dims are in ggml order (the row length first), as _gguf_bytes takes them."""
    U32, F32, BOOL, STR, ARR = 4, 6, 7, 8, 9
    V = cfg["vocab_size"]
    p = "muse-glimmer."
    kv = [("general.architecture", STR, "muse-glimmer"), ("general.name", STR, "muse glimmer tiny")]
    for k, v in (("block_count", cfg["num_hidden_layers"]), ("context_length", cfg["context_length"]),
                 ("embedding_length", cfg["hidden_size"]), ("feed_forward_length", cfg["intermediate_size"]),
                 ("attention.head_count", cfg["num_attention_heads"]),
                 ("attention.head_count_kv", cfg["num_key_value_heads"]),
                 ("attention.key_length", cfg["head_dim"]), ("attention.value_length", cfg["head_dim"]),
                 ("attention.sliding_window", cfg["sliding_window"])):
        kv.append((p + k, U32, int(v)))
    kv += [(p + "rope.freq_base", F32, float(cfg["rope_theta"])),
           (p + "attention.layer_norm_rms_epsilon", F32, float(cfg["rms_norm_eps"])),
           (p + "post_norm_eps", F32, float(cfg["post_norm_eps"])),
           (p + "final_logit_softcapping", F32, float(cfg["final_logit_softcapping"])),
           (p + "logit_scale", F32, float(cfg["logit_scale"])),
           (p + "attention.sliding_window_pattern", ARR,
            (BOOL, list(cfg["sliding_window_pattern"]))),
           ("tokenizer.ggml.model", STR, "gpt2"),
           ("tokenizer.ggml.tokens", ARR, (STR, [f"<0x{b:02X}>" for b in range(V)])),
           ("tokenizer.ggml.token_type", ARR, (5, [1] * V)),
           ("tokenizer.ggml.merges", ARR, (STR, [])),
           ("tokenizer.ggml.bos_token_id", U32, cfg["bos_token_id"]),
           ("tokenizer.ggml.eos_token_id", U32, cfg["eos_token_id"])]
    tensors = []
    for name, t in w.items():
        t = np.ascontiguousarray(t, dtype=np.float32)
        tensors.append((name, 0, list(reversed(t.shape)), t.tobytes()))
    Path(path).write_bytes(_gguf_bytes(kv, tensors))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="a directory: model.gguf goes here")
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--vocab", type=int, default=100)
    ap.add_argument("--layers", type=int, default=2,
                    help="layer count (the engine test uses 52; the sliding pattern "
                         "alternates [L,G] over whatever count is given)")
    args = ap.parse_args()
    cfg = tiny_config(vocab=args.vocab, layers=args.layers)
    w = random_weights(cfg, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_gguf(out / "model.gguf", cfg, w)
    print(f"tiny Muse Glimmer -> {out / 'model.gguf'} "
          f"({sum(v.size for v in w.values()) / 1e6:.2f}M parameters, {len(w)} tensors, seed {args.seed})")


if __name__ == "__main__":
    main()
