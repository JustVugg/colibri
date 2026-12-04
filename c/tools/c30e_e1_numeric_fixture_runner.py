#!/usr/bin/env python3
"""Build/run the bounded C30e numeric-state fixture and record provenance.

Diagnostic only. Exercises the real c30e_state_trace under C30E_FIRST_DIVERGENCE
on a tiny synthetic Model: no GGUF, no weights, no GPU, no service. Verifies the
hash trace format is unchanged and that numeric values are capped and finite.
Raw traces are written outside version control under --evidence-dir.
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
        print("+", exe, td, args.n, args.layers, flush=True)
        stdout = subprocess.run([str(exe), str(td), str(args.n), args.layers],
                                check=True, capture_output=True, text=True,
                                timeout=30, env=env).stdout
        binary_sha = digest(exe)
        for name in ("hash.trace", "numeric.trace"):
            (outdir / name).write_bytes((td / name).read_bytes())

    hash_lines = (outdir / "hash.trace").read_text().splitlines()
    num_lines = (outdir / "numeric.trace").read_text().splitlines()
    hdr = re.match(r"^(\S+) pos=-?\d+ rows=\d+ kv_len=\d+ prefix_len=\d+ ncap=(\d+)$",
                   num_lines[0]) if num_lines else None
    kinds, finite, capped = {}, True, True
    for ln in num_lines[1:]:
        m = re.match(r"^(\S+) pos=-?\d+ layer=(\d+) kind=(\S+) n=(\d+)(.*)$", ln)
        if not m:
            finite = False
            continue
        n = int(m.group(4))
        vals = [float(x) for x in m.group(5).split()]
        kinds[m.group(3)] = kinds.get(m.group(3), 0) + 1
        if n > args.n or len(vals) != n:
            capped = False
        finite = finite and all(math.isfinite(v) for v in vals)
    valid = (bool(hdr) and int(hdr.group(2)) == args.n and len(hash_lines) == 3
             and len(num_lines) == 5 and finite and capped
             and kinds == {"rec": 1, "conv": 1, "kvK": 1, "kvV": 1})
    result = {
        "purpose": "diagnostic numeric-state instrumentation validation; not E1 qualification",
        "run_id": args.run_id, "git_head": git_head(),
        "config": {"n": args.n, "layers": args.layers},
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine()},
        "provenance": {
            "fixture_source_sha256": digest(FIXTURE),
            "engine_source_sha256": digest(ENGINE),
            "compare_tool_sha256": digest(COMPARE),
            "fixture_binary_sha256": binary_sha,
        },
        "validation": {
            "hash_lines": len(hash_lines), "numeric_lines": len(num_lines),
            "kinds": kinds, "all_finite": finite, "all_capped": capped,
            "valid": valid, "stdout": stdout.strip(),
        },
    }
    result["provenance"]["hash_trace_sha256"] = digest(outdir / "hash.trace")
    result["provenance"]["numeric_trace_sha256"] = digest(outdir / "numeric.trace")
    (outdir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    # Self-comparison sanity check (diagnostic report only).
    cc = subprocess.run([sys.executable, str(COMPARE), "--cpu", str(outdir / "numeric.trace"),
                         "--other", str(outdir / "numeric.trace")],
                        capture_output=True, text=True, timeout=30)
    print(cc.stdout.strip().splitlines()[-2:])
    print(f"VALID={valid} evidence={outdir}")
    return 0 if valid and cc.returncode == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"numeric fixture runner failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
