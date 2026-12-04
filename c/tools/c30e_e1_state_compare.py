#!/usr/bin/env python3
"""Compare bounded numeric state traces from two C30e diagnostic arms.

Reads the `C30E_STATE_NUMERIC` files produced under the C30E_FIRST_DIVERGENCE
build gate. This is a REPORTING tool: it never changes an acceptance tolerance,
qualification gate or arithmetic contract. A missing pair is reported, not
silently treated as equal. Hash traces remain the authoritative integrity record.
"""
import argparse
import json
import re
import sys
from pathlib import Path

HDR = re.compile(r"^(?P<event>\S+) pos=(?P<pos>-?\d+) rows=(?P<rows>-?\d+) "
                 r"kv_len=(?P<kv>-?\d+) prefix_len=(?P<pfx>-?\d+)(?: ncap=(?P<ncap>\d+))?")
ROW = re.compile(r"^(?P<event>\S+) pos=(?P<pos>-?\d+) layer=(?P<layer>\d+) "
                 r"kind=(?P<kind>\S+) n=(?P<n>\d+)(?P<vals>(?:\s+\S+)*)$")


def load(path):
    out = {"headers": {}, "values": {}}
    for line in path.read_text(errors="replace").splitlines():
        m = HDR.match(line)
        if m:
            d = m.groupdict()
            out["headers"][(d["event"], int(d["pos"]))] = d
            continue
        m = ROW.match(line)
        if m:
            d = m.groupdict()
            vals = tuple(float(x) for x in d["vals"].split())
            out["values"][(d["event"], int(d["pos"]), int(d["layer"]), d["kind"])] = vals
    return out


def compare(a_path, b_path, a_label, b_label, tolerance):
    a, b = load(a_path), load(b_path)
    keys = sorted(set(a["values"]) | set(b["values"]),
                  key=lambda k: (k[0], k[1], k[2], k[3]))
    rows = []
    for k in keys:
        av, bv = a["values"].get(k), b["values"].get(k)
        if av is None or bv is None:
            rows.append({"event": k[0], "pos": k[1], "layer": k[2], "kind": k[3],
                         "status": "missing",
                         "present": {a_label: av is not None, b_label: bv is not None}})
            continue
        if len(av) != len(bv):
            rows.append({"event": k[0], "pos": k[1], "layer": k[2], "kind": k[3],
                         "status": "length_mismatch", "n": [len(av), len(bv)]})
            continue
        diffs = [abs(float(x) - float(y)) for x, y in zip(av, bv)]
        rows.append({"event": k[0], "pos": k[1], "layer": k[2], "kind": k[3],
                     "n": len(av), "max_abs_diff": max(diffs) if diffs else 0.0,
                     "mean_abs_diff": (sum(diffs) / len(diffs)) if diffs else 0.0,
                     "exact": all(d == 0.0 for d in diffs),
                     "within_tolerance": all(d <= tolerance for d in diffs)})
    summary = {
        "files": {a_label: str(a_path), b_label: str(b_path)},
        "tolerance": tolerance,
        "header_keys": {a_label: len(a["headers"]), b_label: len(b["headers"])},
        "pairs": len(rows),
        "missing": sum(r.get("status") == "missing" for r in rows),
        "length_mismatch": sum(r.get("status") == "length_mismatch" for r in rows),
        "exact": sum(r.get("exact", False) for r in rows),
        "within_tolerance": sum(r.get("within_tolerance", False) for r in rows),
        "all_within_tolerance": bool(rows) and all(
            r.get("within_tolerance", False) for r in rows),
        "rows": rows,
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu", required=True, type=Path, help="CPU numeric trace")
    ap.add_argument("--other", required=True, type=Path, help="Metal/other numeric trace")
    ap.add_argument("--cpu-label", default="cpu")
    ap.add_argument("--other-label", default="metal")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="report-only comparison tolerance (default 0 = exact)")
    ap.add_argument("--out", type=Path, help="optional JSON output path")
    args = ap.parse_args()
    for p in (args.cpu, args.other):
        if not p.is_file():
            print(f"missing trace: {p}", file=sys.stderr)
            return 2
    s = compare(args.cpu, args.other, args.cpu_label, args.other_label, args.tolerance)
    text = json.dumps(s, indent=2, sort_keys=True, allow_nan=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(f"\npairs={s['pairs']} exact={s['exact']} within_tolerance="
          f"{s['within_tolerance']} missing={s['missing']} "
          f"length_mismatch={s['length_mismatch']}")
    print("DIAGNOSTIC REPORT ONLY - not an E1 qualification result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
