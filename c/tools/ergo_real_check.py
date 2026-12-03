#!/usr/bin/env python3
"""Hold ergo.c's reading of the REAL Ergo release to Amazon's BF16 release.

The tiny oracle (make_ergo_ref.py) pins the architecture; it shares one fact
with the engine -- how an MXFP4 expert is read. This pins that fact, and the
real dimensions, against the full-precision checkpoint:

  experts   for a few (layer, expert) pairs, the MXFP4 release's up_proj and
            down_proj decoded the engine's way (low nibble = even column,
            e2m1 * 2^(e8m0 - 127), stored [out, in]) against Ergo-bf16's
            tensors (stored [in, out]). The MXFP4 is a quantisation of the BF16,
            so the check is a cosine: ~0.99 for the right reading, ~0 for a
            swapped nibble order, a wrong scale group or the wrong expert. The
            swapped reading is printed beside it, so the margin is visible.

  layer 0   transformers' ErgoModel cut to its first layer (a sliding-window
            attention with interleaved RoPE and q/k norms, the dense relu^2 MLP,
            the sandwich norms and both residual gates) on the BF16 release's
            weights, against `ERGO_LAYERS=1 ergo` on a 32-token prompt.
            In two steps, so the machine with the 2 TB of releases needs only
            numpy:  --layer0-extract DIR --engine ./ergo   (numpy)
                    --layer0-compare DIR                   (torch + transformers)

Reads only what it uses.
"""

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


class Shards:
    def __init__(self, root):
        self.root = Path(root)
        self.map = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers = {}

    def meta(self, name):
        fname = self.map[name]
        if fname not in self.headers:
            with open(self.root / fname, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.headers[fname] = (json.loads(f.read(n)), 8 + n)
        header, base = self.headers[fname]
        return self.root / fname, header[name], base

    def read(self, name, index=None):
        """the tensor, or its slice [index] along the first dim"""
        path, m, base = self.meta(name)
        dt = {"F32": (np.float32, 4), "BF16": (np.uint16, 2), "U8": (np.uint8, 1)}[m["dtype"]]
        shape = m["shape"]
        a, b = m["data_offsets"]
        if index is not None:
            per = (b - a) // shape[0]
            a, shape = a + index * per, shape[1:]
            b = a + per
        with open(path, "rb") as f:
            f.seek(base + a)
            arr = np.frombuffer(f.read(b - a), dtype=dt[0]).reshape(shape)
        if m["dtype"] == "BF16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        return arr


def decode(packed, scales, low_first=True, group=32):
    lo, hi = packed & 15, packed >> 4
    pair = (lo, hi) if low_first else (hi, lo)
    nib = np.stack(pair, axis=-1).reshape(packed.shape[0], -1)
    sc = np.ldexp(np.float32(1), scales.astype(np.int32) - 127).astype(np.float32)
    return E2M1[nib] * np.repeat(sc, group, axis=-1)


def cosine(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def check_experts(mx, bf, pairs):
    worst = 1.0
    for layer, expert in pairs:
        for mat in ("up_proj", "down_proj"):
            name = f"layers.{layer}.feed_forward.{mat}"
            q, s = mx.read(name, expert), mx.read(name + "_scale", expert)
            ref = bf.read(name, expert).T            # bf16 stored [in, out] -> [out, in]
            right = decode(q, s)
            swapped = decode(q, s, low_first=False)
            c_right, c_swap = cosine(right, ref), cosine(swapped, ref)
            rel = float(np.linalg.norm(right - ref) / (np.linalg.norm(ref) + 1e-30))
            print(f"L{layer} E{expert} {mat:9s} cos {c_right:.5f}  (nibbles swapped {c_swap:+.4f})  rel err {rel:.4f}")
            worst = min(worst, c_right)
    return worst


LAYER0 = {"attention.wqkv.weight": "self_attn.qkv_proj.weight", "attention.wo.weight": "self_attn.o_proj.weight",
          "attention.q_norm.weight": "self_attn.q_norm.weight", "attention.k_norm.weight": "self_attn.k_norm.weight",
          "attention_norm.weight": "input_layernorm.weight", "post_attention_norm.weight": "post_attention_layernorm.weight",
          "ffn_norm.weight": "pre_feedforward_layernorm.weight", "post_ffn_norm.weight": "post_feedforward_layernorm.weight",
          "post_attention_residual.scale": "attention_residual_gate.weight",
          "post_ffn_residual.scale": "feedforward_residual_gate.weight",
          "feed_forward.up.weight": "mlp.up_proj.weight", "feed_forward.down.weight": "mlp.down_proj.weight"}


def layer0_extract(engine, mx_dir, bf_dir, ids, out):
    """numpy only, on the machine holding both releases: the engine's residual
    after layer 0 (ERGO_LAYERS=1, f32 dense), and what transformers needs to
    compute the same -- the prompt's embedding rows and layer 0's tensors."""
    import os
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    env = {"ERGO_LAYERS": "1", "ERGO_DENSE_BITS": "32", "ERGO_TRACE": str(out / "engine_trace.f32")}
    r = subprocess.run([engine, str(mx_dir), "--ids", " ".join(map(str, ids)), "--ngen", "1"],
                       env=dict(os.environ, **env), capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"engine failed:\n{r.stderr[-3000:]}")
    bf = Shards(bf_dir)
    np.stack([bf.read("tok_embeddings.weight", i) for i in ids]).astype(np.float32).tofile(out / "embeds.f32")
    np.savez(out / "layer0.npz", **{k: np.asarray(bf.read("layers.0." + k), dtype=np.float32) for k in LAYER0})
    (out / "config.json").write_text((Path(bf_dir) / "config.json").read_text())
    (out / "ids.json").write_text(json.dumps(ids))
    print(f"extracted to {out}")


def layer0_compare(work):
    """torch + transformers: ErgoModel cut to its first layer, fed the same
    embedding rows, against the engine's residual after layer 0."""
    import torch
    from transformers import AutoConfig
    from transformers.models.ergo.modeling_ergo import ErgoModel
    work = Path(work)
    ids = json.loads((work / "ids.json").read_text())
    cfg = AutoConfig.from_pretrained(work)
    cfg.num_hidden_layers = 1
    cfg.layer_types = cfg.layer_types[:1]
    cfg.mlp_layer_types = cfg.mlp_layer_types[:1]
    cfg.vocab_size = 8                                   # the table is never used: rows come in as embeds
    model = ErgoModel(cfg).float().eval()
    tensors = np.load(work / "layer0.npz")
    sd = {"layers.0." + v: torch.from_numpy(tensors[k]) for k, v in LAYER0.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.startswith(("embed_tokens", "norm"))]
    if missing or unexpected:
        sys.exit(f"layer-0 load: missing {missing}, unexpected {unexpected}")
    H = cfg.hidden_size
    embeds = torch.from_numpy(np.fromfile(work / "embeds.f32", dtype=np.float32).reshape(1, len(ids), H))
    got = {}
    model.layers[0].register_forward_hook(lambda mod, inp, out: got.__setitem__("h", out[0] if isinstance(out, tuple) else out))
    with torch.no_grad():
        model(inputs_embeds=embeds)
    theirs = got["h"][0].numpy()
    ours = np.fromfile(work / "engine_trace.f32", dtype=np.float32).reshape(-1, len(ids), H)
    emb_rel = float(np.linalg.norm(ours[0] - embeds[0].numpy()) / np.linalg.norm(embeds[0].numpy()))
    rel = float(np.linalg.norm(ours[1] - theirs) / np.linalg.norm(theirs))
    per_pos = [float(np.linalg.norm(ours[1][t] - theirs[t]) / np.linalg.norm(theirs[t])) for t in range(len(ids))]
    print(f"embedding rows rel err {emb_rel:.2e}; layer 0 residual rel err {rel:.2e} (worst position {max(per_pos):.2e})")
    return rel


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mxfp4", help="the Amazon-FMR/Ergo release dir")
    ap.add_argument("--bf16", help="the Amazon-FMR/Ergo-bf16 release dir")
    ap.add_argument("--pairs", default="1:0,1:255,33:17,63:128", help="layer:expert pairs to compare")
    ap.add_argument("--layer0-extract", metavar="DIR", help="with --engine: write the layer-0 comparison's inputs to DIR")
    ap.add_argument("--engine", help="the ergo binary")
    ap.add_argument("--layer0-compare", metavar="DIR", help="run transformers on DIR (from --layer0-extract) and compare")
    ap.add_argument("--ids", default="2 818 5279 563 496 6077 9106 31799 563 1032 27863 236743 1327 506 7706 236761 "
                                     "107 2094 1003 3340 532 1083 2338 5640 594 2915 3271 236764 1048 108 4532 1306")
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split()]
    if args.layer0_compare:
        return 0 if layer0_compare(args.layer0_compare) < 1e-3 else 1
    if not (args.mxfp4 and args.bf16):
        ap.error("--mxfp4 and --bf16 are needed")
    mx, bf = Shards(args.mxfp4), Shards(args.bf16)
    pairs = [tuple(int(x) for x in p.split(":")) for p in args.pairs.split(",")]
    worst = check_experts(mx, bf, pairs)
    ok = worst > 0.98
    print(f"experts: worst cosine {worst:.5f} -> {'OK' if ok else 'FAIL'}")
    if args.layer0_extract:
        if not args.engine:
            ap.error("--layer0-extract needs --engine")
        layer0_extract(args.engine, args.mxfp4, args.bf16, ids, args.layer0_extract)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
