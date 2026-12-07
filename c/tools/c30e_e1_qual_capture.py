#!/usr/bin/env python3
"""Offline structural validator for a private qualification-only checkpoint.

No engine launch or model read. The independent reviewer supplies expected
dimensions from a separately bound snapshot, not from the capture itself.
"""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

HEADER = struct.Struct("<IIiiiI")
MAGIC = 0x51314543
META, IDS, ROUTE_IDS, ROUTE_WEIGHTS, K, V, REC, CONV, LOGITS, DONE = range(1, 11)


def validate(path, spec):
    end = spec["end"]
    layers = spec["layers"]
    attn = set(spec["attention_layers"])
    rows = spec["rows"]
    heads = spec["kv_heads"]
    seen = set()
    digests = {}
    with path.open("rb") as f:
        while hdr := f.read(HEADER.size):
            if len(hdr) != HEADER.size:
                raise ValueError("truncated header")
            magic, kind, pos, layer, row, size = HEADER.unpack(hdr)
            if magic != MAGIC or pos != end or kind not in range(1, 11):
                raise ValueError("invalid record header")
            key = (kind, layer, row)
            if key in seen or DONE in (k for k, _, _ in seen):
                raise ValueError("duplicate or trailing record")
            seen.add(key)
            expected = {
                META: 32, IDS: rows * 4, ROUTE_IDS: spec["topk"] * 4,
                ROUTE_WEIGHTS: spec["topk"] * 4,
                K: spec["head_dim"] * spec["kv_bytes"],
                V: spec["head_dim"] * spec["kv_bytes"],
                REC: spec["rec_cells"] * 4, CONV: spec["conv_cells"] * 4,
                LOGITS: spec["vocab"] * 4, DONE: 0,
            }[kind]
            if size != expected:
                raise ValueError(f"wrong record size: {key}")
            payload = f.read(size)
            if len(payload) != size:
                raise ValueError("truncated payload")
            if kind == META and struct.unpack("<8i", payload) != (
                rows, end, end, layers, spec["vocab"], spec["topk"],
                heads, spec["head_dim"],
            ):
                raise ValueError("inconsistent forward metadata or prefix")
            if kind in (LOGITS, ROUTE_WEIGHTS, REC, CONV) and not all(
                math.isfinite(v) for (v,) in struct.iter_unpack("<f", payload)
            ):
                raise ValueError("non-finite float payload")
            if kind in (K, V):
                if spec["kv_bytes"] == 2:
                    if any((v & 0x7c00) == 0x7c00
                           for (v,) in struct.iter_unpack("<H", payload)):
                        raise ValueError("non-finite f16 state")
                elif not all(math.isfinite(v) for (v,) in struct.iter_unpack("<f", payload)):
                    raise ValueError("non-finite f32 state")
            if kind == ROUTE_IDS:
                ids = [v for (v,) in struct.iter_unpack("<i", payload)]
                if len(set(ids)) != len(ids) or any(
                    v < 0 or v >= spec["experts"] for v in ids
                ):
                    raise ValueError("invalid routed expert")
            digests[f"{kind}:{layer}:{row}"] = hashlib.sha256(payload).hexdigest()
    expected_keys = {(META, -1, -1), (IDS, -1, -1), (DONE, -1, -1)}
    expected_keys |= {(LOGITS, -1, r) for r in range(rows - spec["logit_rows"], rows)}
    for layer in range(layers):
        if layer in attn:
            expected_keys |= {(kind, layer, t * heads + h)
                              for kind in (K, V) for t in range(end)
                              for h in range(heads)}
        else:
            expected_keys |= {(kind, layer, -1) for kind in (REC, CONV)}
        if layer in spec["routed_layers"]:
            expected_keys |= {(kind, layer, r) for kind in (ROUTE_IDS, ROUTE_WEIGHTS)
                              for r in range(rows)}
    if seen != expected_keys:
        raise ValueError(f"coverage mismatch missing={len(expected_keys-seen)} extra={len(seen-expected_keys)}")
    whole = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            whole.update(chunk)
    return {"complete": True, "records": len(seen),
            "file_sha256": whole.hexdigest(),
            "payloads": digests}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", required=True, type=Path)
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--compare", type=Path, help="another same-profile checkpoint")
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    try:
        result = validate(args.capture, spec)
        if args.compare:
            other = validate(args.compare, spec)
            result["byte_identical"] = result["payloads"] == other["payloads"]
            if not result["byte_identical"]:
                raise ValueError("pinned repeatability mismatch")
        # Print only counts and digests; full private values never go to stdout.
        print(json.dumps({k: v for k, v in result.items() if k != "payloads"}, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(json.dumps({"complete": False, "error": str(e)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
