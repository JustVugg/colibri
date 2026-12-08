#!/usr/bin/env python3
"""Rewrite an FP8 checkpoint with every routed expert's scale sidecars kept together, bytes unchanged.

Qwen3.8-Flash-Next's FP8 release stores a layer's gate/up `weight_scale_inv` tensors as one byte range of a
shard and its down ones as another. Qwen4-35B-A3B's stores a layer's sidecars ahead of its weights, an expert at
a time: expert 0's down, gate and up scales, expert 1's, ..., then the F8 weights (down, gate, up an expert) --
neither group is a range of its own there, the 768 of a layer are one. This writes that order from a checkpoint
in the first, so the two layouts of the same model can be compared (make qwen38-fp8-scale-layout-check). It
reads and writes the safetensors container itself: no torch, no numpy.

    safetensors_interleave_scales.py [options] SRC_DIR DST_DIR

    --layout together   the release's order above: a layer's sidecars one unbroken run (the default)
    --layout apart      an expert's sidecars after its own weights: a run an expert, the weights between them
    --shards 2          the upper half of every layer's experts in a second shard: a layer's sidecars in two files
                        (Qwen4-35B-A3B's layer 0 lies across model-00011 and model-00012 this way)
    --f32               BF16 sidecars written as F32, the same values (the release's are F32)
    --overlap           layer 0's second sidecar given the first one's byte range in the header: a broken file,
                        which the loader must refuse a bank for
"""
import argparse
import json
import re
import shutil
import struct
import sys
from pathlib import Path

EXPERT = re.compile(r"^(.*layers\.(\d+)\.mlp\.experts\.)(\d+)\.(gate_proj|up_proj|down_proj)\.weight(_scale_inv)?$")


def read_shard(path):
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n))
        data = fh.read()
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        out[name] = (info["dtype"], info["shape"], data[begin:end])
    return out


def order_key(name, layout):
    m = EXPERT.match(name)
    if not m:
        return (0, name)
    layer, expert, kind, scale = int(m.group(2)), int(m.group(3)), m.group(4), bool(m.group(5))
    rank = {"down_proj": 0, "gate_proj": 1, "up_proj": 2}[kind]   # Qwen4's order, weights and sidecars alike
    if layout == "apart":
        return (1, m.group(1), layer, expert, int(scale), rank)
    return (1, m.group(1), layer, int(not scale), expert, rank)


def shard_of(name, shards, experts):
    m = EXPERT.match(name)
    return 1 if shards == 2 and m and int(m.group(3)) >= experts // 2 else 0


def bf16_to_f32(blob):
    out = bytearray(len(blob) * 2)
    out[2::4], out[3::4] = blob[0::2], blob[1::2]   # the same value: the half's 16 bits are the float's upper 16
    return bytes(out)


def write_shard(path, names, tensors, overlap):
    header, blobs, at = {"__metadata__": {"format": "pt"}}, [], 0
    for name in names:
        dtype, shape, blob = tensors[name]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(blob)]}
        blobs.append(blob)
        at += len(blob)
    if overlap:
        first, second = overlap
        header[second]["data_offsets"] = list(header[first]["data_offsets"])
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        for blob in blobs:
            fh.write(blob)


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("src"), ap.add_argument("dst")
    ap.add_argument("--layout", choices=("together", "apart"), default="together")
    ap.add_argument("--shards", type=int, choices=(1, 2), default=1)
    ap.add_argument("--f32", action="store_true")
    ap.add_argument("--overlap", action="store_true")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    tensors = {}
    for shard in sorted(src.glob("*.safetensors")):
        for name, value in read_shard(shard).items():
            if name in tensors:
                sys.exit(f"{name}: in two shards")
            tensors[name] = value
    scales = [n for n in tensors if EXPERT.match(n) and n.endswith("_scale_inv")]
    if not scales:
        sys.exit(f"{src}: no routed-expert weight_scale_inv tensors (not an FP8 checkpoint)")
    if a.f32:
        for name in scales:
            dtype, shape, blob = tensors[name]
            if dtype == "BF16":
                tensors[name] = ("F32", shape, bf16_to_f32(blob))
    experts = 1 + max(int(EXPERT.match(n).group(3)) for n in scales)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for item in src.iterdir():
        if item.is_file() and item.suffix != ".safetensors" and item.name != "model.safetensors.index.json":
            shutil.copy2(item, dst / item.name)
    ordered = sorted(tensors, key=lambda n: order_key(n, a.layout))
    for k in range(a.shards):
        names = [n for n in ordered if shard_of(n, a.shards, experts) == k]
        overlap = None
        if a.overlap and k == 0:
            first = [n for n in names if n in scales and int(EXPERT.match(n).group(2)) == 0][:2]
            overlap = (first[0], first[1])
        name = "model.safetensors" if a.shards == 1 else f"model-{k + 1:05d}-of-{a.shards:05d}.safetensors"
        write_shard(dst / name, names, tensors, overlap)
    print(f"{dst}: {len(tensors)} tensors in {a.shards} shard{'s' if a.shards > 1 else ''}, layout {a.layout}"
          f"{', F32 sidecars' if a.f32 else ''}{', two sidecars on one range' if a.overlap else ''}")


if __name__ == "__main__":
    main()
