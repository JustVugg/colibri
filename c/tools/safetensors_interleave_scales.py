#!/usr/bin/env python3
"""Rewrite an FP8 checkpoint's shards as one, with every routed expert's scale sidecars kept together.

Qwen3.8-Flash-Next's FP8 release stores a layer's gate/up `weight_scale_inv` tensors as one byte range of a
shard and its down ones as another; Qwen4-35B-A3B's stores them an expert at a time (gate, up, down, the next
expert's gate, ...). This writes the second order from a checkpoint in the first, bytes unchanged, so the two
layouts of the same model can be compared (make qwen38-fp8-scale-layout-check). It reads and writes the
safetensors container itself: no torch, no numpy.

    safetensors_interleave_scales.py SRC_DIR DST_DIR
"""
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


def order_key(name):
    m = EXPERT.match(name)
    if not m:
        return (0, name)
    layer, expert, kind, scale = int(m.group(2)), int(m.group(3)), m.group(4), bool(m.group(5))
    # an expert's weights as Qwen4 has them (down, gate, up), then, after the layer's weights, its scales (gate, up, down)
    rank = {"down_proj": 0, "gate_proj": 1, "up_proj": 2} if not scale else {"gate_proj": 0, "up_proj": 1, "down_proj": 2}
    return (1, m.group(1), layer, int(scale), expert, rank[kind])


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    tensors = {}
    for shard in sorted(src.glob("*.safetensors")):
        for name, value in read_shard(shard).items():
            if name in tensors:
                sys.exit(f"{name}: in two shards")
            tensors[name] = value
    if not any(EXPERT.match(n) and n.endswith("_scale_inv") for n in tensors):
        sys.exit(f"{src}: no routed-expert weight_scale_inv tensors (not an FP8 checkpoint)")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for item in src.iterdir():
        if item.is_file() and item.suffix != ".safetensors" and item.name != "model.safetensors.index.json":
            shutil.copy2(item, dst / item.name)
    header, blobs, at = {"__metadata__": {"format": "pt"}}, [], 0
    for name in sorted(tensors, key=order_key):
        dtype, shape, blob = tensors[name]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(blob)]}
        blobs.append(blob)
        at += len(blob)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(dst / "model.safetensors", "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        for blob in blobs:
            fh.write(blob)
    print(f"{dst}: {len(tensors)} tensors in one shard, each routed expert's scale sidecars together")


if __name__ == "__main__":
    main()
