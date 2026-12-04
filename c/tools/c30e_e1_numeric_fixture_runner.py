#!/usr/bin/env python3
"""Build/run the bounded C30e numeric-state fixture and record provenance.

Diagnostic only. Exercises the real c30e_state_trace under C30E_FIRST_DIVERGENCE
on a tiny synthetic Model: no GGUF, no weights, no GPU, no service. Verifies the
hash trace format is unchanged, that numeric values are capped and finite, and
that they equal deterministic expected samples. Negative controls exercise the
comparison tool's changed/missing/duplicate/malformed/non-finite/header and
checkpoint detection, plus paired controls where both traces omit the same
checkpoint or the same records. Raw traces are written outside version control.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

C = Path(__file__).resolve().parents[1]
REPO = C.parent
FIXTURE = C / "tests" / "c30e_e1_numeric_state_fixture.c"
ENGINE = C / "qwen36.c"
COMPARE = C / "tools" / "c30e_e1_state_compare.py"
DEFAULT_EVIDENCE = REPO.parent / "c30e-e1-evidence" / "numeric-fixtures"
EVENT, POS = "fixture_checkpoint", "3"
FIXTURE_COVERAGE = {
    "checkpoints": [{"event": EVENT, "positions": [POS],
                     "min_records": 4, "min_kinds": 2}],
    "forbidden_events": [],
}


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def expected_samples(n, layers):
    exp = {}
    if 0 in layers:
        exp[(EVENT, POS, "0", "rec")] = tuple(float(i + 1) for i in range(min(n, 8)))
        exp[(EVENT, POS, "0", "conv")] = tuple(float(100 + i) for i in range(min(n, 8)))
    if 1 in layers:
        exp[(EVENT, POS, "1", "kvK")] = tuple(float(30 + j) for j in range(min(n, 4)))
        exp[(EVENT, POS, "1", "kvV")] = tuple(float(1030 + j) for j in range(min(n, 4)))
    return exp


def mutants(text):
    lines = text.splitlines()
    idx = next((i for i, ln in enumerate(lines) if " kind=rec " in ln), None)
    if idx is None:
        return {}
    first = lines[idx].split()
    vi = next((i for i, tok in enumerate(first) if re.fullmatch(r"-?[\d.eE+-]+", tok)
               and i > 3), None)
    if vi is None:
        return {}
    out = {}
    changed = list(lines)
    changed[idx] = " ".join(first[:vi] + ["9.5"] + first[vi + 1:])
    out["changed_value"] = "\n".join(changed) + "\n"
    out["missing_record"] = "\n".join(ln for ln in lines if " kind=kvV " not in ln) + "\n"
    out["duplicate_record"] = text + lines[idx] + "\n"
    for name, token in (("non_finite", "nan"), ("malformed_value", "oops")):
        m = list(lines)
        m[idx] = " ".join(first[:vi] + [token] + first[vi + 1:])
        out[name] = "\n".join(m) + "\n"
    out["header_mismatch"] = text.replace("kv_len=4", "kv_len=5", 1)
    out["checkpoint_mismatch"] = "\n".join(
        lines[:idx] + [lines[idx].replace(EVENT, "other_checkpoint", 1)] +
        lines[idx + 1:]) + "\n"
    for name, reject_kv in (("rollback_ok", 3), ("rollback_bad", 5)):
        extra = [
            "before_settle_first_row_kv pos=3 rows=1 kv_len=3 prefix_len=3 ncap=8",
            "controlled_accept pos=3 rows=2 kv_len=4 prefix_len=4 ncap=8",
            f"controlled_reject pos=3 rows=1 kv_len={reject_kv} "
            f"prefix_len={reject_kv} ncap=8",
        ]
        out[name] = text + "\n".join(extra) + "\n"
    return out


def control_expectation(name, s):
    kinds = s["issues"]["by_kind"]
    if name == "changed_value":
        return s["exact"] < s["pairs"] and any(
            r.get("max_abs_diff", 0) > 0 for r in s["rows"])
    if name == "missing_record":
        return s["missing"] > 0
    if name == "duplicate_record":
        return kinds.get("duplicate_row", 0) > 0
    if name == "non_finite":
        return kinds.get("malformed_or_non_finite", 0) > 0
    if name == "malformed_value":
        return kinds.get("malformed_or_non_finite", 0) > 0
    if name == "header_mismatch":
        return s["header_mismatch"] > 0
    if name == "checkpoint_mismatch":
        return s["missing"] > 0
    checks = s.get("state_checks", [])
    if name == "rollback_ok":
        return len(checks) == 2 and all(c["ok"] for c in checks)
    if name == "rollback_bad":
        return any(not c["ok"] for c in checks)
    if name in ("both_missing_checkpoint", "both_missing_records"):
        coverage = s.get("coverage", [])
        return bool(coverage) and not all(c["ok"] for c in coverage)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE)
    ap.add_argument("--run-id", default=time.strftime("run-%Y%m%dT%H%M%S"))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--layers", default="0,1")
    args = ap.parse_args()
    if sys.platform != "darwin":
        print("unsupported: validated on macOS", file=sys.stderr)
        return 1
    nn = max(1, min(args.n, 64))
    layers = {int(x) for x in args.layers.split(",") if x.strip()}
    outdir = args.evidence_dir / args.run_id
    outdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
                "OMP_NUM_THREADS": "1"})
    with tempfile.TemporaryDirectory(prefix="c30e-num-") as td:
        td = Path(td)
        exe = td / "c30e_e1_numeric_state_fixture"
        cmd = ["clang", "-O1", "-Wno-deprecated-declarations",
               "-DC30E_FIRST_DIVERGENCE", "-Xpreprocessor", "-fopenmp",
               "-I/opt/homebrew/opt/libomp/include", FIXTURE,
               "-Wl,-dead_strip", "-L/opt/homebrew/opt/libomp/lib", "-lomp",
               "-framework", "Accelerate", "-lc++", "-lm", "-o", exe]
        print("+", " ".join(map(str, cmd)), flush=True)
        subprocess.run([str(x) for x in cmd], check=True, timeout=180, env=env)
        print("+", exe, td, nn, args.layers, flush=True)
        stdout = subprocess.run([str(exe), str(td), str(nn), args.layers],
                                check=True, capture_output=True, text=True,
                                timeout=30, env=env).stdout
        binary_sha = digest(exe)
        for name in ("hash.trace", "numeric.trace"):
            (outdir / name).write_bytes((td / name).read_bytes())

    hash_lines = (outdir / "hash.trace").read_text().splitlines()
    num_text = (outdir / "numeric.trace").read_text()
    num_lines = num_text.splitlines()
    hdr = re.match(r"^(\S+) pos=-?\d+ rows=\d+ kv_len=\d+ prefix_len=\d+ ncap=(\d+)$",
                   num_lines[0]) if num_lines else None
    hdr_fields = dict(tok.split("=", 1) for tok in num_lines[0].split()[1:]) if num_lines else {}
    expected_hdr = {"pos": POS, "rows": "1", "kv_len": "4", "prefix_len": "4",
                    "ncap": str(nn)}
    parsed, kinds, finite, capped = {}, {}, True, True
    for ln in num_lines[1:]:
        m = re.match(r"^(\S+) pos=(-?\d+) layer=(\d+) kind=(\S+) n=(\d+)(.*)$", ln)
        if not m:
            finite = False
            continue
        n = int(m.group(5))
        vals = tuple(float(x) for x in m.group(6).split())
        parsed[(m.group(1), m.group(2), m.group(3), m.group(4))] = vals
        kinds[m.group(4)] = kinds.get(m.group(4), 0) + 1
        if n > nn or len(vals) != n:
            capped = False
        finite = finite and all(math.isfinite(v) for v in vals)
    expected = expected_samples(nn, layers)
    expected_ok = (parsed == expected and hdr_fields == expected_hdr)
    valid_structure = (bool(hdr) and len(hash_lines) == 3 and len(num_lines) == 5
                       and finite and capped and kinds ==
                       {"rec": 1, "conv": 1, "kvK": 1, "kvV": 1})

    # Self-comparison and negative controls (diagnostic report only).
    ctrldir = outdir / "controls"
    ctrldir.mkdir(exist_ok=True)
    covpath = outdir / "expected-coverage.json"
    covpath.write_text(json.dumps(FIXTURE_COVERAGE, indent=2, sort_keys=True) + "\n")
    covargs = ["--expect-coverage", str(covpath)]
    self_check = subprocess.run([sys.executable, str(COMPARE), "--cpu",
                                 str(outdir / "numeric.trace"),
                                 "--other", str(outdir / "numeric.trace"), *covargs],
                                capture_output=True, text=True, timeout=30)
    pairs = mutants(num_text)
    no_event = "\n".join(ln for ln in num_lines if EVENT not in ln) + "\n"
    no_kvv = "\n".join(ln for ln in num_lines if " kind=kvV " not in ln) + "\n"
    pairs["both_missing_checkpoint"] = (no_event, no_event)
    pairs["both_missing_records"] = (no_kvv, no_kvv)
    controls = {}
    for name, item in sorted(pairs.items()):
        a_text, b_text = item if isinstance(item, tuple) else (num_text, item)
        ap = ctrldir / f"{name}.a.numeric"
        mp = ctrldir / f"{name}.numeric"
        jp = ctrldir / f"{name}.json"
        ap.write_text(a_text)
        mp.write_text(b_text)
        cp = subprocess.run([sys.executable, str(COMPARE), "--cpu", str(ap),
                             "--other", str(mp), "--out", str(jp), *covargs],
                             capture_output=True, text=True, timeout=30)
        try:
            s = json.loads(jp.read_text())
        except (OSError, ValueError):
            s = {"issues": {"by_kind": {}}, "rows": []}
        controls[name] = {
            "detected": bool(control_expectation(name, s)),
            "missing": s.get("missing", 0),
            "header_mismatch": s.get("header_mismatch", 0),
            "issue_kinds": s.get("issues", {}).get("by_kind", {}),
            "compare_exit": cp.returncode,
            "coverage_failures": [f for c in s.get("coverage", [])
                                  for f in c.get("failures", [])],
        }

    valid = (valid_structure and expected_ok and self_check.returncode == 0 and
             all(c["detected"] for c in controls.values()))
    result = {
        "purpose": "diagnostic numeric-state instrumentation validation; not E1 qualification",
        "run_id": args.run_id, "git_head": git_head(),
        "config": {"n": args.n, "effective_n": nn, "layers": args.layers},
        "expected_coverage": FIXTURE_COVERAGE,
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine()},
        "provenance": {
            "fixture_source_sha256": digest(FIXTURE),
            "engine_source_sha256": digest(ENGINE),
            "compare_tool_sha256": digest(COMPARE),
            "fixture_binary_sha256": binary_sha,
            "hash_trace_sha256": digest(outdir / "hash.trace"),
            "numeric_trace_sha256": digest(outdir / "numeric.trace"),
        },
        "validation": {
            "hash_lines": len(hash_lines), "numeric_lines": len(num_lines),
            "kinds": kinds, "all_finite": finite, "all_capped": capped,
            "header_fields": hdr_fields, "expected_header": expected_hdr,
            "expected_values": {"/".join(k): list(v) for k, v in sorted(expected.items())},
            "parsed_values": {"/".join(k): list(v) for k, v in sorted(parsed.items())},
            "expected_values_equal": expected_ok,
            "structure_ok": valid_structure,
            "self_compare_exit": self_check.returncode,
            "negative_controls": controls,
            "stdout": stdout.strip(), "valid": valid,
        },
    }
    (outdir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"expected_values_equal={expected_ok} "
          f"controls={sum(c['detected'] for c in controls.values())}/{len(controls)}")
    print(f"VALID={valid} evidence={outdir}")
    return 0 if valid else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"numeric fixture runner failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
