#!/usr/bin/env python3
"""ergo.c against transformers' Ergo code on the REAL MXFP4 checkpoint.

The tiny oracle (tools/make_ergo_tiny.py + make_ergo_ref.py) pins the math on a
checkpoint stored like the release. This pins the release itself: its names, its
(in, out) router and shared expert, its MXFP4 experts at their real size, its F32
embedding, its config. Maintainer tool, run by hand on a machine that has the
first shards; nothing here runs in CI.

  python3 tools/ergo_real_check.py --model DIR --engine ./ergo [--layers N]

The reference is transformers' ErgoForCausalLM (models/ergo, the files pinned in
make_ergo_ref.py) with the first N layers, built on the meta device so nothing is
allocated before it is loaded. Its non-expert weights get the checkpoint's bytes
under the names transformers' own conversion rules for "ergo" give them
(conversion_mapping.py: the renames, the router and shared expert transposed
back); its experts are NOT materialized (256 experts of a layer are 68 GB at f32)
but dequantized when routed: the layer's up_proj and down_proj are stacks that
build expert e's f32 matrix, (in, out) as transformers holds it, when its eager
forward indexes them. The math is still the library's own.

What is compared, at every prompt position: the logits (max absolute difference,
relative to the logit range), the argmax, and the KL divergence of the engine's
distribution from the reference's.
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_ergo_ref as R  # noqa: E402  (the pinned files and the MXFP4 decoder)


class Shards:
    """Tensor lookup across the checkpoint's shards, read on demand."""

    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        self.where = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers = {}

    def header(self, shard):
        if shard not in self.headers:
            with open(self.dir / shard, "rb") as fh:
                size = struct.unpack("<Q", fh.read(8))[0]
                self.headers[shard] = (json.loads(fh.read(size)), 8 + size)
        return self.headers[shard]

    def meta(self, name):
        header, base = self.header(self.where[name])
        return header[name], base

    def raw(self, name, first=None, count=None):
        """The tensor, or `count` entries of its first axis from `first`."""
        meta, base = self.meta(name)
        dtype = {"F32": np.float32, "U8": np.uint8, "BF16": np.uint16}[meta["dtype"]]
        shape = list(meta["shape"])
        lo, hi = meta["data_offsets"]
        if first is not None:
            row = (hi - lo) // shape[0]
            lo, hi, shape[0] = lo + first * row, lo + (first + count) * row, count
        with open(self.dir / self.where[name], "rb") as fh:
            fh.seek(base + lo)
            data = fh.read(hi - lo)
        return meta["dtype"], np.frombuffer(data, dtype=dtype).reshape(shape)

    def f32(self, name):
        dtype, arr = self.raw(name)
        if dtype == "BF16":
            return (arr.astype(np.uint32) << 16).view(np.float32)
        if dtype == "F32":
            return arr.astype(np.float32)
        raise SystemExit(f"{name}: {dtype} is not a float tensor")


def ergo_rules():
    """transformers' checkpoint conversion for "ergo": (regex, replacement, transpose)
    in the library's order, read from its own rule objects."""
    from transformers import conversion_mapping as cm
    rules = []
    for op in cm._build_checkpoint_conversion_mapping()["ergo"]:
        src, dst = op.source_patterns, op.target_patterns
        src = src[0] if isinstance(src, (list, tuple)) else src
        dst = dst[0] if isinstance(dst, (list, tuple)) else dst
        transpose = type(op).__name__ == "WeightConverter"
        if transpose and not all(type(o).__name__ == "Transpose" for o in op.operations):
            raise SystemExit(f"the ergo conversion has an operation this check does not apply: {op.operations}")
        rules.append((src, dst, transpose))
    return rules


def hf_name(name, rules):
    """A checkpoint name as transformers names it, and whether it is transposed."""
    transpose = False
    for src, dst, tr in rules:
        if re.search(src, name):
            if tr:   # a converter names its target whole, under the layer's prefix
                layer = re.match(r"^(?:model\.)?layers\.(\d+)\.", name)
                name = (f"model.layers.{layer.group(1)}." if layer else "") + dst
                transpose = True
            else:
                name = re.sub(src, dst, name)
    return name, transpose


def truncated_config(config, layers):
    config = {k: v for k, v in config.items() if k != "quantization_config"}
    config["num_hidden_layers"] = layers
    config["torch_dtype"] = "float32"
    return config


def build_reference(shards, config, layers):
    import torch
    from transformers import ErgoConfig, ErgoForCausalLM

    class LazyStack:
        """A layer's up_proj or down_proj: expert e's f32 matrix (in, out), dequantized
        from the release's MXFP4 when the eager forward indexes it."""

        def __init__(self, name):
            self.name = name

        def __getitem__(self, e):
            e = int(e)
            _, codes = shards.raw(self.name, e, 1)
            _, scale = shards.raw(self.name + "_scale", e, 1)
            w = R.mxfp4_dequant(codes, scale)[0]          # (out, in)
            return torch.from_numpy(np.ascontiguousarray(w.T))

    cfg = ErgoConfig(**truncated_config(config, layers))
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = ErgoForCausalLM(cfg)
    for i, layer in enumerate(model.model.layers):
        experts = getattr(layer.mlp, "experts", None)
        if experts is None:
            continue
        for part in ("up_proj", "down_proj"):
            del experts._parameters[part]
            object.__setattr__(experts, part, LazyStack(f"layers.{i}.feed_forward.{part}"))
    model.to_empty(device="cpu")
    # the RoPE tables are buffers built at init: rebuild them off the meta device
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg)
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    rules, filled = ergo_rules(), set()
    for name in shards.where:
        m = re.match(r"^layers\.(\d+)\.", name)
        if m and int(m.group(1)) >= layers:
            continue
        if re.search(r"feed_forward\.(up|down)_proj(_scale)?$", name):
            continue   # the lazy stacks
        target, transpose = hf_name(name, rules)
        value = shards.f32(name)
        if transpose:
            value = np.ascontiguousarray(value.T)
        dst = params.get(target, buffers.get(target))
        if dst is None:
            raise SystemExit(f"{name} -> {target}: not a weight of the model")
        if tuple(dst.shape) != value.shape:
            raise SystemExit(f"{name} -> {target}: {value.shape} vs {tuple(dst.shape)}")
        with torch.no_grad():
            dst.copy_(torch.from_numpy(value))
        filled.add(target)
    missing = [n for n in list(params) + [b for b in buffers if "rotary" not in b] if n not in filled]
    if missing:
        raise SystemExit(f"weights the checkpoint did not fill: {missing}")
    return model.eval()


def engine_logits(engine, model_dir, ids, layers, dense_bits, vocab):
    with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as tmp:
        path = tmp.name
    env = dict(os.environ, ERGO_LOGITS=path, ERGO_LAYERS=str(layers), ERGO_DENSE_BITS=dense_bits)
    try:
        run = subprocess.run([engine, str(model_dir), "--ids", " ".join(map(str, ids)), "--ngen", "1"],
                             env=env, capture_output=True, text=True, timeout=7200)
        if run.returncode:
            raise SystemExit(f"engine exited {run.returncode}:\n{run.stderr[-3000:]}")
        print(run.stderr.strip().splitlines()[-2], file=sys.stderr)
        return np.fromfile(path, dtype=np.float32).reshape(len(ids), vocab)
    finally:
        os.unlink(path)


def compare(name, ours, theirs):
    diff = np.abs(ours - theirs)
    span = float(theirs.max() - theirs.min())
    same = int((ours.argmax(-1) == theirs.argmax(-1)).sum())

    def logsoftmax(x):
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))
    lt, lo = logsoftmax(theirs.astype(np.float64)), logsoftmax(ours.astype(np.float64))
    kl = float((np.exp(lt) * (lt - lo)).sum(-1).max())
    print(f"[real] {name}: argmax {same}/{len(ours)}, max |diff| {diff.max():.3e} "
          f"({diff.max() / span:.2e} of the logit range), max KL {kl:.2e}")
    return same == len(ours)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--layers", type=int, default=4, help="the first N layers (their shards must be there)")
    parser.add_argument("--prompt", default="The capital of Italy is Rome. The capital of France is")
    parser.add_argument("--ids", default=None, help="prompt token ids instead of --prompt")
    parser.add_argument("--dense-bits", default="0", help="the engine's ERGO_DENSE_BITS")
    args = parser.parse_args()
    import torch
    R.check_pins()
    model_dir = Path(args.model)
    config = json.loads((model_dir / "config.json").read_text())
    if args.ids:
        ids = [int(t) for t in args.ids.split()]
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        ids = [config.get("bos_token_id", 2)] + tok.encode(args.prompt, add_special_tokens=False).ids
    print(f"[real] {args.layers} of {config['num_hidden_layers']} layers, {len(ids)} prompt tokens: {ids}",
          file=sys.stderr)
    ours = engine_logits(args.engine, model_dir, ids, args.layers, args.dense_bits, config["vocab_size"])
    shards = Shards(model_dir)
    model = build_reference(shards, config, args.layers)
    with torch.no_grad():
        theirs = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
    ok = compare(f"{args.layers} layers, ERGO_DENSE_BITS={args.dense_bits}", ours, theirs)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
