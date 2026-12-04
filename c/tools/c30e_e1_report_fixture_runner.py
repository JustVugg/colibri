#!/usr/bin/env python3
"""Build/run the bounded C30e engine-report fixture and validate the parser.

Diagnostic only. The fixture includes the PRODUCTION qwen36.c under the same
COLI_METAL / C30E_FIRST_DIVERGENCE gates as the gated engine, sets deterministic
counters, and calls the real q36_e1_iq2_report(). Therefore the report text is
genuine production output, not a fabricated copy of the log format. No model
weights, GPU dispatch, service or full-target run is involved.

The captured text is fed to the same backend_evidence()/verify_backend() used by
the comparison harness. This qualifies the fixture logging contract only; it is
NOT actual full-model runtime evidence.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

C = Path(__file__).resolve().parents[1]
REPO = C.parent
FIXTURE = C / "tests" / "c30e_e1_report_fixture.c"
ENGINE = C / "qwen36.c"
TOOL = C / "tools" / "c30e_e1_compare.py"
DEFAULT_EVIDENCE = REPO.parent / "c30e-e1-evidence" / "report-fixtures"
spec = importlib.util.spec_from_file_location("c30e_e1_compare", TOOL)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(mode, ev, checks):
    expected = {
        "requested": 1, "backend_initialized": 1, "registration_state": 1,
        "registration_intervals": 78, "registration_failed": 0,
        "registration_bytes": 5399347200, "eligible_matrices": 120,
        "confirmed_dispatched_completed_host_matrices": 96, "pending_cpu": 0,
        "operations": 256, "invalid": 1 if mode == "bad-accounting" else 0,
    }
    for k, v in expected.items():
        if ev.get(k) != v:
            checks.append(f"{mode}: {k}={ev.get(k)!r} != {v}")
    p = ev["phases"]
    if p["prefill"] != {"gpu": 100, "cpu": 20, "discarded_gpu": 0}:
        checks.append(f"{mode}: prefill={p['prefill']}")
    if p["decode"] != {"gpu": 200, "cpu": 0, "discarded_gpu": 0}:
        checks.append(f"{mode}: decode={p['decode']}")
    if mode in ("bad", "bad-accounting"):
        vb = compare.verify_backend(ev, True, mode == "bad")
        if mode == "bad-accounting" and vb["accounting_valid"]:
            checks.append("bad-accounting: invalid accounting not detected")
        if mode == "bad" and all(vb.values()):
            checks.append("bad: discarded GPU work accepted as success")
        if mode == "bad" and vb["no_discarded_gpu"]:
            checks.append("bad: discarded GPU work not detected")
        return
    if mode == "reject":
        if p["verify"] != {"gpu": 40, "cpu": 5, "discarded_gpu": 0}:
            checks.append(f"{mode}: verify={p['verify']}")
        if not all(compare.verify_backend(ev, True, True).values()):
            checks.append(f"{mode}: verify_backend failed")
    else:
        if p["verify"] is not None:
            checks.append(f"{mode}: unexpected verify phase {p['verify']}")
        if not all(compare.verify_backend(ev, True, False).values()):
            checks.append(f"{mode}: verify_backend failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE)
    ap.add_argument("--run-id", default=time.strftime("run-%Y%m%dT%H%M%S"))
    args = ap.parse_args()
    if sys.platform != "darwin":
        print("unsupported: validated on macOS", file=sys.stderr)
        return 1
    outdir = args.evidence_dir / args.run_id
    try:
        outdir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"EVIDENCE REFUSED: {exc}", file=sys.stderr)
        return 2
    env = dict(os.environ)
    env.update({"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
                "OMP_NUM_THREADS": "1"})
    with tempfile.TemporaryDirectory(prefix="c30e-report-") as td:
        exe = Path(td) / "c30e_e1_report_fixture"
        cmd = ["clang", "-O1", "-Wno-deprecated-declarations",
               "-DC30E_FIRST_DIVERGENCE", "-DCOLI_METAL", "-Xclang", "-fopenmp",
               "-I/opt/homebrew/opt/libomp/include", FIXTURE, "-Wl,-dead_strip",
               "-L/opt/homebrew/opt/libomp/lib", "-lomp", "-framework", "Accelerate",
               "-framework", "Metal", "-framework", "Foundation", "-lc++", "-lm",
               "-o", exe]
        subprocess.run([str(x) for x in cmd], check=True, timeout=180, env=env,
                       capture_output=True, text=True)
        binary_sha = digest(exe)
        modes = {}
        for mode in ("ordinary", "reject", "bad", "bad-accounting"):
            p = subprocess.run([str(exe), mode], check=True, capture_output=True,
                               text=True, timeout=30, env=env)
            logpath = outdir / f"{mode}.log"
            logpath.write_text(p.stderr)
            modes[mode] = p.stderr

    checks = []
    parsed = {}
    for mode, text in modes.items():
        ev = compare.backend_evidence(text)
        parsed[mode] = ev
        if not ev["verbose_line"] or not ev["accounting_line"]:
            checks.append(f"{mode}: missing genuine verbose/accounting line")
        check(mode, ev, checks)
    result = {
        "purpose": "fixture-qualified engine logging contract; not full-model evidence",
        "run_id": args.run_id,
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "provenance": {
            "fixture_source_sha256": digest(FIXTURE),
            "engine_source_sha256": digest(ENGINE),
            "parser_tool_sha256": digest(TOOL),
            "fixture_binary_sha256": binary_sha,
            "logs": {m: {"sha256": digest(outdir / f"{m}.log")} for m in modes},
        },
        "parsed": parsed, "checks": checks, "valid": not checks,
    }
    (outdir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"modes={','.join(modes)} checks_failed={len(checks)} VALID={result['valid']} "
          f"evidence={outdir}")
    for c in checks[:10]:
        print("  FAIL", c, file=sys.stderr)
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"report fixture runner failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
