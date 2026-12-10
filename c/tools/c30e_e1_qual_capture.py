#!/usr/bin/env python3
"""Offline, bounded-memory validator and storage preflight for private E1 captures.

No engine launch or model read. Dimensions must come from an independently
bound snapshot. The writer's canonical order is part of the capture format.
"""
import argparse
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path

HEADER = struct.Struct("<IIiiiI")
MAGIC = 0x51314543
META, IDS, ROUTE_IDS, ROUTE_WEIGHTS, K, V, REC, CONV, LOGITS, DONE = range(1, 11)
CHUNK = 1 << 20
STORAGE_RESERVE = 256 << 20


def shape(spec):
    fields = ("end", "layers", "rows", "logit_rows", "topk", "kv_heads",
              "head_dim", "kv_bytes", "rec_cells", "conv_cells", "vocab", "experts")
    for field in fields:
        value = spec[field]
        if type(value) is not int or value < 1 or value > 0x7fffffff:
            raise ValueError(f"invalid {field}")
    if spec["kv_bytes"] not in (2, 4) or spec["logit_rows"] > spec["rows"] or \
       spec["rows"] > spec["end"] or spec["topk"] > spec["experts"] or \
       spec["topk"] > 256 or spec["layers"] > 64:
        raise ValueError("inconsistent shape")
    for name in ("attention_layers", "routed_layers"):
        values = spec[name]
        if not isinstance(values, list) or any(
            type(v) is not int or v < 0 or v >= spec["layers"] for v in values
        ) or len(set(values)) != len(values):
            raise ValueError(f"invalid {name}")
    # The writer's layer, row and payload fields are 32/32/32 bits.
    if spec["end"] * spec["kv_heads"] > 0x7fffffff:
        raise ValueError("logical KV row index overflow")
    # Route records are written by forwards only. The R2 post-restore
    # checkpoint is captured with no forward (the cache retains no prefix
    # routing), so its spec sets route_rows=0; older specs omit the field
    # and keep route_rows == rows exactly.
    route_rows = spec.get("route_rows", spec["rows"])
    if type(route_rows) is not int or route_rows < 0 or route_rows > spec["rows"]:
        raise ValueError("invalid route_rows")


def records(spec):
    """Exact emission order; O(1) memory even at upper context."""
    end, rows, heads = (spec[k] for k in ("end", "rows", "kv_heads"))
    route_rows = spec.get("route_rows", rows)
    routed, attn = set(spec["routed_layers"]), set(spec["attention_layers"])
    for layer in range(spec["layers"]):
        if layer in routed:
            for row in range(route_rows):
                yield (ROUTE_IDS, layer, row, spec["topk"] * 4)
                yield (ROUTE_WEIGHTS, layer, row, spec["topk"] * 4)
    yield (META, -1, -1, 32)
    yield (IDS, -1, -1, rows * 4)
    for layer in range(spec["layers"]):
        if layer in attn:
            for t in range(end):
                for h in range(heads):
                    row = t * heads + h
                    yield (K, layer, row, spec["head_dim"] * spec["kv_bytes"])
                    yield (V, layer, row, spec["head_dim"] * spec["kv_bytes"])
        else:
            yield (REC, layer, -1, spec["rec_cells"] * 4)
            yield (CONV, layer, -1, spec["conv_cells"] * 4)
    for row in range(rows - spec["logit_rows"], rows):
        yield (LOGITS, -1, row, spec["vocab"] * 4)
    yield (DONE, -1, -1, 0)


def expected_size(spec):
    shape(spec)
    attn = len(spec["attention_layers"])
    dn = spec["layers"] - attn
    route_rows = spec.get("route_rows", spec["rows"])
    route = len(spec["routed_layers"]) * route_rows * 2
    kv = attn * spec["end"] * spec["kv_heads"] * 2
    count = route + kv + dn * 2 + spec["logit_rows"] + 3
    payload = (len(spec["routed_layers"]) * route_rows * spec["topk"] * 8 +
               kv * spec["head_dim"] * spec["kv_bytes"] +
               dn * (spec["rec_cells"] + spec["conv_cells"]) * 4 +
               spec["logit_rows"] * spec["vocab"] * 4 + 32 + spec["rows"] * 4)
    if max(spec["topk"] * 4, spec["head_dim"] * spec["kv_bytes"],
           spec["rec_cells"] * 4, spec["conv_cells"] * 4,
           spec["vocab"] * 4, spec["rows"] * 4) > 0xffffffff:
        raise ValueError("record exceeds writer's 32-bit payload limit")
    return count, count * HEADER.size + payload


def preflight(output, spec):
    count, total = expected_size(spec)
    if not output.is_absolute() or not output.parent.is_dir() or output.exists():
        raise ValueError("output must be a fresh absolute path in an existing directory")
    available = shutil.disk_usage(output.parent).free
    if available < total + STORAGE_RESERVE:
        raise ValueError("insufficient storage for capture plus 256 MiB reserve")
    return {"storage_admissible": True, "expected_records": count,
            "expected_bytes": total, "free_bytes": available,
            "reserve_bytes": STORAGE_RESERVE, "engine_started": False}


def validate(path, spec):
    count, total = expected_size(spec)
    if path.stat().st_size != total:
        raise ValueError("capture size differs from complete expected coverage")
    digest = hashlib.sha256()
    end = spec["end"]
    with path.open("rb") as f:
        for kind, layer, row, size in records(spec):
            hdr = f.read(HEADER.size)
            if len(hdr) != HEADER.size:
                raise ValueError("missing or truncated record")
            digest.update(hdr)
            if HEADER.unpack(hdr) != (MAGIC, kind, end, layer, row, size):
                raise ValueError(f"missing, duplicate or out-of-order record at {kind}:{layer}:{row}")
            remaining = size
            route_ids = set() if kind == ROUTE_IDS else None
            while remaining:
                data = f.read(min(CHUNK, remaining))
                if not data:
                    raise ValueError("truncated payload")
                remaining -= len(data)
                digest.update(data)
                if kind == META and struct.unpack("<8i", data) != (
                    spec["rows"], end, end, spec["layers"], spec["vocab"],
                    spec["topk"], spec["kv_heads"], spec["head_dim"],
                ):
                    raise ValueError("inconsistent forward metadata or prefix")
                if kind in (LOGITS, ROUTE_WEIGHTS, REC, CONV) and any(
                    not math.isfinite(v) for (v,) in struct.iter_unpack("<f", data)
                ):
                    raise ValueError("non-finite float payload")
                if kind in (K, V):
                    if spec["kv_bytes"] == 2:
                        if any((v & 0x7c00) == 0x7c00 for (v,) in struct.iter_unpack("<H", data)):
                            raise ValueError("non-finite f16 state")
                    elif any(not math.isfinite(v) for (v,) in struct.iter_unpack("<f", data)):
                        raise ValueError("non-finite f32 state")
                if kind == ROUTE_IDS:
                    for (v,) in struct.iter_unpack("<i", data):
                        if v < 0 or v >= spec["experts"] or v in route_ids:
                            raise ValueError("invalid routed expert")
                        route_ids.add(v)
        if f.read(1):
            raise ValueError("trailing record")
    return {"complete": True, "records": count, "file_sha256": digest.hexdigest(),
            "bytes": total}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path)
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--compare", type=Path, help="distinct same-profile checkpoint")
    ap.add_argument("--preflight-output", type=Path, help="check fresh output path and free storage only")
    args = ap.parse_args()
    try:
        spec = json.loads(args.spec.read_text())
        if bool(args.capture) == bool(args.preflight_output) or \
           (args.preflight_output and args.compare):
            raise ValueError("choose capture validation or storage preflight")
        if args.preflight_output:
            result = preflight(args.preflight_output, spec)
        else:
            result = validate(args.capture, spec)
            if args.compare:
                if args.capture.resolve() == args.compare.resolve():
                    raise ValueError("comparison requires a distinct capture")
                other = validate(args.compare, spec)
                result["byte_identical"] = result["file_sha256"] == other["file_sha256"]
                if not result["byte_identical"]:
                    raise ValueError("pinned repeatability mismatch")
        print(json.dumps(result, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, struct.error) as e:
        print(json.dumps({"complete": False, "error": str(e)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
