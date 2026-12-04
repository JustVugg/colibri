#!/usr/bin/env python3
"""Compare bounded numeric state traces from two C30e diagnostic arms.

Reads the `C30E_STATE_NUMERIC` files produced under the C30E_FIRST_DIVERGENCE
build gate. This is a REPORTING tool: it never changes an acceptance tolerance,
qualification gate or arithmetic contract. A missing pair, duplicate record,
malformed/non-finite value or differing logical header is reported explicitly,
never silently treated as equal. Hash traces remain the authoritative integrity
record. Exit 0 means the two traces are structurally clean and logically and
numerically identical at every reported checkpoint.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

HDR = re.compile(r"^(?P<event>\S+) pos=(?P<pos>-?\d+) rows=(?P<rows>-?\d+) "
                 r"kv_len=(?P<kv>-?\d+) prefix_len=(?P<pfx>-?\d+)(?: ncap=(?P<ncap>\d+))?")
ROW = re.compile(r"^(?P<event>\S+) pos=(?P<pos>-?\d+) layer=(?P<layer>\d+) "
                 r"kind=(?P<kind>\S+) n=(?P<n>\d+)(?P<vals>(?:\s+\S+)*)$")


def load(path):
    out = {"headers": {}, "values": {}, "issues": []}
    for lineno, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        m = HDR.match(line)
        if m:
            d = m.groupdict()
            key = (d["event"], int(d["pos"]))
            if key in out["headers"]:
                out["issues"].append({"line": lineno, "kind": "duplicate_header",
                                      "key": list(key)})
            else:
                out["headers"][key] = d
            continue
        m = ROW.match(line)
        if m:
            d = m.groupdict()
            key = (d["event"], int(d["pos"]), int(d["layer"]), d["kind"])
            if key in out["values"]:
                out["issues"].append({"line": lineno, "kind": "duplicate_row",
                                      "key": list(key)})
                continue
            vals, bad = [], False
            for tok in d["vals"].split():
                try:
                    v = float(tok)
                except ValueError:
                    bad = True
                    break
                if not math.isfinite(v):
                    bad = True
                    break
                vals.append(v)
            if bad:
                out["issues"].append({"line": lineno, "kind": "malformed_or_non_finite",
                                      "key": list(key)})
            elif len(vals) != int(d["n"]):
                out["issues"].append({"line": lineno, "kind": "value_count_mismatch",
                                      "key": list(key), "n": int(d["n"]),
                                      "actual": len(vals)})
            else:
                out["values"][key] = tuple(vals)
            continue
        if line.strip():
            out["issues"].append({"line": lineno, "kind": "malformed_line",
                                  "text": line[:120]})
    return out


def rollback_checks(trace, label):
    """Check controlled speculative semantics using recorded logical lengths."""
    checks = []
    headers = trace["headers"]
    settled = {(pos): h for (event, pos), h in headers.items()
               if event == "before_settle_first_row_kv"}
    for pos, h in sorted(settled.items()):
        r = headers.get(("controlled_reject", pos))
        a = headers.get(("controlled_accept", pos))
        if r:
            ok = (int(r["kv"]) == int(h["kv"]) and
                  int(r["pfx"]) == int(h["pfx"]))
            checks.append({"label": label, "pos": pos, "kind": "rollback_length",
                           "ok": ok,
                           "before_settle": [int(h["kv"]), int(h["pfx"])],
                           "controlled_reject": [int(r["kv"]), int(r["pfx"])]})
        if r and a:
            dk = int(a["kv"]) - int(r["kv"])
            checks.append({"label": label, "pos": pos, "kind": "settle_consumes_one_row",
                           "ok": dk == 1,
                           "accept_minus_reject_kv_len": dk,
                           "prefix_len": [int(r["pfx"]), int(a["pfx"])]})
    return checks


def coverage_check(trace, spec, label):
    """Check a single trace against an explicit expected-coverage contract.

    This is evaluated independently per file: two traces that omit the same
    checkpoint or the same records both fail. `spec` is a JSON object with
    `checkpoints` (event, positions or "*"/min_positions, min_records,
    min_kinds) and `forbidden_events`.
    """
    failures = []
    headers, values = trace["headers"], trace["values"]
    seen_events = {e for e, _ in headers}
    if spec.get("exact_checkpoints"):
        expected = {(req["event"], int(pos))
                    for req in spec["checkpoints"] for pos in req["positions"]}
        actual = set(headers)
        for key in sorted(expected - actual):
            failures.append(f"missing checkpoint {key}")
        for key in sorted(actual - expected):
            failures.append(f"unexpected checkpoint {key}")
    for event in spec.get("forbidden_events", []):
        if event in seen_events:
            failures.append(f"forbidden event {event} present")
    for req in spec.get("checkpoints", []):
        event = req["event"]
        positions = req.get("positions", "*")
        if positions == "*":
            present = sorted({p for e, p in headers if e == event})
            need = int(req.get("min_positions", 1))
            if len(present) < need:
                failures.append(f"{event}: {len(present)} positions < {need}")
            wanted = present
        else:
            wanted = [int(p) for p in positions]
            missing = [p for p in wanted if (event, p) not in headers]
            if missing:
                failures.append(f"{event}: missing checkpoints {missing}")
        for pos in wanted:
            rows = [k for k in values if k[0] == event and k[1] == pos]
            if "records" in req:
                expected_records = {(int(r["layer"]), r["kind"]): int(r["n"])
                                    for r in req["records"]}
                actual_records = {(k[2], k[3]): len(values[k]) for k in rows}
                if actual_records != expected_records:
                    failures.append(f"{event} pos={pos}: records {actual_records} "
                                    f"!= expected {expected_records}")
                continue
            if len(rows) < int(req.get("min_records", 1)):
                failures.append(f"{event} pos={pos}: {len(rows)} records "
                                f"< {req.get('min_records', 1)}")
            kinds = {k[3] for k in rows}
            if len(kinds) < int(req.get("min_kinds", 1)):
                failures.append(f"{event} pos={pos}: {len(kinds)} kinds "
                                f"< {req.get('min_kinds', 1)}")
    return {"label": label, "ok": not failures, "failures": failures}


def compare(a_path, b_path, a_label, b_label, tolerance, coverage_spec=None):
    a, b = load(a_path), load(b_path)
    headers = {}
    for label, trace in ((a_label, a), (b_label, b)):
        for (event, pos), h in trace["headers"].items():
            headers.setdefault((event, pos), {})[label] = h
    keys = sorted(set(a["values"]) | set(b["values"]),
                  key=lambda k: (k[0], k[1], k[2], k[3]))
    rows = []
    for k in keys:
        av, bv = a["values"].get(k), b["values"].get(k)
        base = {"event": k[0], "pos": k[1], "layer": k[2], "kind": k[3]}
        if av is None or bv is None:
            rows.append({**base, "status": "missing",
                         "present": {a_label: av is not None, b_label: bv is not None}})
            continue
        hs = headers.get((k[0], k[1]), {})
        ha, hb = hs.get(a_label), hs.get(b_label)
        if not ha or not hb:
            rows.append({**base, "status": "missing_header"})
            continue
        logical = {f: (ha[f], hb[f]) for f in ("rows", "kv", "pfx")
                   if ha[f] != hb[f]}
        if logical:
            rows.append({**base, "status": "header_mismatch", "logical": logical})
            continue
        if len(av) != len(bv):
            rows.append({**base, "status": "length_mismatch", "n": [len(av), len(bv)]})
            continue
        diffs = [abs(x - y) for x, y in zip(av, bv)]
        rows.append({**base, "n": len(av),
                     "max_abs_diff": max(diffs) if diffs else 0.0,
                     "mean_abs_diff": (sum(diffs) / len(diffs)) if diffs else 0.0,
                     "exact": all(d == 0.0 for d in diffs),
                     "within_tolerance": all(d <= tolerance for d in diffs)})
    state_checks = rollback_checks(a, a_label) + rollback_checks(b, b_label)
    issues = ({**x, "file": a_label} for x in a["issues"])
    issues = list(issues) + [{**x, "file": b_label} for x in b["issues"]]
    summary = {
        "files": {a_label: str(a_path), b_label: str(b_path)},
        "tolerance": tolerance,
        "header_keys": {a_label: len(a["headers"]), b_label: len(b["headers"])},
        "pairs": len(rows),
        "missing": sum(r.get("status") == "missing" for r in rows),
        "length_mismatch": sum(r.get("status") == "length_mismatch" for r in rows),
        "header_mismatch": sum(r.get("status") == "header_mismatch" for r in rows),
        "missing_header": sum(r.get("status") == "missing_header" for r in rows),
        "issues": {"total": len(issues), "by_kind": {
            k: sum(i["kind"] == k for i in issues)
            for k in sorted({i["kind"] for i in issues})},
            "samples": issues[:20]},
        "state_checks": state_checks,
        "coverage": ([coverage_check(a, coverage_spec, a_label),
                       coverage_check(b, coverage_spec, b_label)]
                     if coverage_spec else []),
        "logical_state_equal": all(c["ok"] for c in state_checks) and
                               not any(r.get("status") == "header_mismatch" for r in rows),
        "exact": sum(r.get("exact", False) for r in rows),
        "within_tolerance": sum(r.get("within_tolerance", False) for r in rows),
        "all_within_tolerance": bool(rows) and all(
            r.get("within_tolerance", False) for r in rows),
        "rows": rows,
    }
    summary["clean"] = bool(rows and summary["issues"]["total"] == 0 and
                            summary["missing"] == 0 and
                            summary["length_mismatch"] == 0 and
                            summary["header_mismatch"] == 0 and
                            summary["missing_header"] == 0 and
                            summary["logical_state_equal"] and all(c["ok"] for c in summary["coverage"]) and
                            summary["all_within_tolerance"])
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu", required=True, type=Path, help="CPU numeric trace")
    ap.add_argument("--other", required=True, type=Path, help="Metal/other numeric trace")
    ap.add_argument("--cpu-label", default="cpu")
    ap.add_argument("--other-label", default="metal")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="report-only comparison tolerance (default 0 = exact)")
    ap.add_argument("--out", type=Path, help="optional JSON output path")
    ap.add_argument("--expect-coverage", type=Path,
                    help="expected checkpoint/record coverage JSON; checked per trace")
    args = ap.parse_args(argv)
    for p in (args.cpu, args.other):
        if not p.is_file():
            print(f"missing trace: {p}", file=sys.stderr)
            return 2
    spec = None
    if args.expect_coverage:
        try:
            spec = json.loads(args.expect_coverage.read_text())
        except (OSError, ValueError) as exc:
            print(f"invalid coverage contract: {exc}", file=sys.stderr)
            return 2
    s = compare(args.cpu, args.other, args.cpu_label, args.other_label,
                args.tolerance, spec)
    text = json.dumps(s, indent=2, sort_keys=True, allow_nan=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(f"\npairs={s['pairs']} exact={s['exact']} within_tolerance="
          f"{s['within_tolerance']} missing={s['missing']} "
          f"length_mismatch={s['length_mismatch']} "
          f"header_mismatch={s['header_mismatch']} issues={s['issues']['total']} "
          f"state_checks={len(s['state_checks'])} "
           f"coverage_ok={all(c['ok'] for c in s['coverage']) if s['coverage'] else 'unspecified'}")
    print("DIAGNOSTIC REPORT ONLY - not an E1 qualification result.")
    return 0 if s["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
