#!/usr/bin/env python3
"""Exact comparator for R2/R3a private numerical captures.

Identity is established by streaming per-record payload digests over the
validated capture record streams (private gated numerical evidence), never
by safe counts/enums/usage alone: two captures with identical sizes and
counts but one different payload byte MUST compare unequal.
Diagnostics are fixed only: kind labels from a fixed table, layer/row
coordinates and sizes. Payload bytes and digests never appear in the
printed summary.

Routes: continuation checkpoints (ends 65/66) compare with routes="exact".
The prefix checkpoint compares cold pre-store (routes present from the
prefill forward) against warm post-restore (routes absent by design --
the cache retains no prefix routing) with routes="prefix_absent_ok":
route coverage differs exactly as specified, every other record kind
must match byte for byte.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import c30e_e1_qual_capture as qual

KIND_LABELS = {qual.META: "META", qual.IDS: "IDS",
               qual.ROUTE_IDS: "ROUTE_IDS", qual.ROUTE_WEIGHTS: "ROUTE_WEIGHTS",
               qual.K: "K", qual.V: "V", qual.REC: "REC", qual.CONV: "CONV",
               qual.LOGITS: "LOGITS", qual.DONE: "DONE"}
ROUTE_KINDS = (qual.ROUTE_IDS, qual.ROUTE_WEIGHTS)
CHUNK = 1 << 20


def record_digests(path, spec):
    """Stream one capture under its spec -> {(kind,layer,row): (size,digest)}.
    Raises ValueError with a fixed message on structural deviation."""
    expected = qual.expected_size(spec)
    if Path(path).stat().st_size != expected[1]:
        raise ValueError("capture size differs from spec")
    out = {}
    with open(path, "rb") as f:
        for kind, layer, row, size in qual.records(spec):
            hdr = f.read(qual.HEADER.size)
            if len(hdr) != qual.HEADER.size:
                raise ValueError("missing or truncated record")
            if qual.HEADER.unpack(hdr) != (qual.MAGIC, kind, spec["end"], layer, row, size):
                raise ValueError("record header out of order")
            digest = hashlib.sha256()
            remaining = size
            while remaining:
                data = f.read(min(CHUNK, remaining))
                if not data:
                    raise ValueError("truncated payload")
                digest.update(data)
                remaining -= len(data)
            out[(kind, layer, row)] = (size, digest.hexdigest())
    return out


def compare_captures(path_a, spec_a, path_b, spec_b, *, routes="exact", label="pair"):
    """Exact comparison. routes: 'exact' or 'prefix_absent_ok' (a=cold with
    routes, b=warm post-restore without). Returns a report whose printed
    summary contains fixed labels/coordinates/counts only."""
    if routes not in ("exact", "prefix_absent_ok"):
        raise ValueError("unknown routes mode")
    a = record_digests(path_a, spec_a)
    b = record_digests(path_b, spec_b)
    kinds = {}
    mismatches = []
    equal = True
    for kind in sorted(set(k for k, _, _ in a) | set(k for k, _, _ in b)):
        a_keys = {k for k in a if k[0] == kind}
        b_keys = {k for k in b if k[0] == kind}
        route_prefix = routes == "prefix_absent_ok" and kind in ROUTE_KINDS
        if route_prefix:
            kind_equal = not b_keys      # warm post-restore: routes absent
            kinds[KIND_LABELS[kind]] = {"records_a": len(a_keys),
                                        "records_b": len(b_keys),
                                        "equal": kind_equal,
                                        "coverage": "cold_present_warm_absent"}
        else:
            kind_equal = a_keys == b_keys and all(a[k] == b[k] for k in a_keys)
            kinds[KIND_LABELS[kind]] = {"records_a": len(a_keys),
                                        "records_b": len(b_keys),
                                        "equal": kind_equal}
            for key in sorted(a_keys ^ b_keys):
                mismatches.append({"kind": KIND_LABELS[kind], "layer": key[1],
                                   "row": key[2], "issue": "record_set_differs"})
            for key in sorted(a_keys & b_keys):
                if a[key] != b[key]:
                    mismatches.append({"kind": KIND_LABELS[kind], "layer": key[1],
                                       "row": key[2], "issue": "payload_differs",
                                       "size": a[key][0]})
        equal = equal and kind_equal
    report = {"label": label, "equal": equal, "routes_mode": routes,
              "kinds": kinds, "mismatch_count": len(mismatches),
              "mismatches": mismatches[:32]}
    return report


def files_equal(path_a, path_b):
    """Streaming byte equality of two cache-object files."""
    pa, pb = Path(path_a), Path(path_b)
    if pa.stat().st_size != pb.stat().st_size:
        return False
    with open(pa, "rb") as fa, open(pb, "rb") as fb:
        while True:
            da, db = fa.read(CHUNK), fb.read(CHUNK)
            if da != db:
                return False
            if not da:
                return True


def compare_cache_objects(dir_a, dir_b):
    """Cache-object immutability/equality across readers: same file-name
    set and byte-identical contents (mtime is LRU metadata, excluded)."""
    names_a = sorted(p.name for p in Path(dir_a).iterdir() if p.is_file())
    names_b = sorted(p.name for p in Path(dir_b).iterdir() if p.is_file())
    equal = names_a == names_b and all(
        files_equal(Path(dir_a) / n, Path(dir_b) / n) for n in names_a)
    return {"equal": equal, "files_a": len(names_a), "files_b": len(names_b),
            "bytes": sum((Path(dir_a) / n).stat().st_size for n in names_a)}


def safe_summary(report):
    """The only form printed outside private evidence: fixed labels,
    coordinates and counts -- never payload bytes or digests."""
    return {"label": report["label"], "equal": report["equal"],
            "routes_mode": report["routes_mode"],
            "kinds": {k: {"records_a": v["records_a"], "records_b": v["records_b"],
                          "equal": v["equal"]} for k, v in report["kinds"].items()},
            "mismatch_count": report["mismatch_count"],
            "mismatches": report["mismatches"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--spec-a", type=Path, required=True)
    ap.add_argument("--spec-b", type=Path, required=True)
    ap.add_argument("--routes", choices=("exact", "prefix_absent_ok"), default="exact")
    ap.add_argument("--label", default="pair")
    ap.add_argument("--report", type=Path, help="private JSON report (digests stay out)")
    args = ap.parse_args()
    try:
        report = compare_captures(args.a, json.loads(args.spec_a.read_text()),
                                  args.b, json.loads(args.spec_b.read_text()),
                                  routes=args.routes, label=args.label)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"label": args.label, "equal": False,
                          "error": "structural_capture_mismatch"}))
        return 1
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(safe_summary(report), sort_keys=True))
    return 0 if report["equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
