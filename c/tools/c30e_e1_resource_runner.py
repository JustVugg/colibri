#!/usr/bin/env python3
"""Build and run the bounded C30e E1 resource-phase fixture.

Diagnostic only: no model load, no registration-policy change, no qualification.
All paths are parameterized. Raw output is written OUTSIDE version control to
--evidence-dir (default: <repo-parent>/c30e-e1-evidence/resource-phases).

Fixture-level admission is deliberately distinct from the full-target gate:
this process caps its own allocations far below 150 MiB and never maps model
weights, so it is admitted up to 3400 MiB of already-used swap; the full-target
gate (<=2600 MiB) is unchanged and must still be applied before any model run.
Any admission or stop failure aborts without a retry.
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

from c30e_e1_memory import run_monitored
import c30e_e1_resource_policy as resource_policy

C = Path(__file__).resolve().parents[1]
REPO = C.parent
DEFAULT_EVIDENCE = REPO.parent / "c30e-e1-evidence" / "resource-phases"
FIXTURE = C / "tests" / "c30e_e1_resource_phases.c"
BACKEND = C / "backend_metal.mm"
HEADER = C / "backend_metal.h"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, *, env, timeout, cwd=C, capture=False):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run([str(x) for x in cmd], cwd=cwd, env=env,
                          timeout=timeout, check=True,
                          capture_output=capture, text=capture)


def free_pct():
    r = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=10)
    m = re.search(r"free percentage:\s*(\d+)%", r.stdout) if r.returncode == 0 else None
    return int(m.group(1)) if m else None


def swap_mib():
    r = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True, timeout=10)
    m = re.search(r"used\s*=\s*([\d.]+)M", r.stdout) if r.returncode == 0 else None
    return float(m.group(1)) if m else None


def stale_processes():
    """Safe stale-engine proof: the raw command line is inspected privately
    in memory (wrapper/interpreter launches included) but only pid/ppid/
    etime and the fixed "engine" classification are returned."""
    out = subprocess.run(["ps", "-axo", "pid,ppid,etime,comm,command"],
                         capture_output=True, text=True, timeout=10).stdout
    found = []
    for ln in out.splitlines()[1:]:
        fields = ln.split(None, 4)
        if len(fields) < 5:
            continue
        pid_s, ppid_s, etime, comm, command = fields
        if "ps -axo" in command or "grep" in fields[3]:
            continue
        if "qwen36" not in comm and "qwen36" not in command:
            continue
        try:
            pid, ppid = int(pid_s), int(ppid_s)
        except ValueError:
            continue
        found.append({"pid": pid, "ppid": ppid,
                      "etime": etime if re.fullmatch(r"[\d:-]+", etime) else "unknown",
                      "class": "engine"})
    return found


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
    ap.add_argument("--object", type=Path, help="reuse a previously built backend object")
    ap.add_argument("--cpu-mib", type=int, default=4)
    ap.add_argument("--map-mib", type=int, default=8)
    ap.add_argument("--elems", type=int, default=262144)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--touch", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--memory-interval", type=float, default=0.5, choices=(0.5, 1.0))
    args = ap.parse_args()
    if sys.platform != "darwin":
        print("unsupported: macOS/Metal required", file=sys.stderr)
        return 1
    outdir = args.evidence_dir / args.run_id
    outdir.mkdir(parents=True, exist_ok=False)

    f0, s0 = free_pct(), swap_mib()
    stale = stale_processes()
    with resource_policy.pressure_observation() as observation:
        gate, selection = resource_policy.select(
            "fixture", lambda: {"free": free_pct(), "swap": swap_mib()}, observation)
        selected_pressure = observation.state
    admitted = gate is not None and not stale
    result = {
        "purpose": "diagnostic resource-phase separation; not E1 qualification",
        "run_id": args.run_id,
        "git_head": git_head(),
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine(), "python": sys.version.split()[0]},
        "admission": {"ok": admitted, "free_pct": f0, "swap_mib": s0,
                      "policy": selection, "pressure_state": selected_pressure,
                      "gate": gate["name"] if gate else None,
                      "strict_profiles_unchanged": True},
        "config": {"cpu_mib": args.cpu_mib, "map_mib": args.map_mib,
                   "elems": args.elems, "iters": args.iters, "touch": args.touch,
                   "timeout_s": args.timeout},
        "provenance": {
            "fixture_source_sha256": digest(FIXTURE),
            "backend_source_sha256": digest(BACKEND),
            "header_sha256": digest(HEADER),
        },
        "phases": [], "phase_lines": [], "stop": None,
    }
    (outdir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not admitted:
        print(f"ADMISSION FAIL free={f0}% swap={s0}MiB stale={stale} - no launch", file=sys.stderr)
        return 2
    print(f"ADMISSION OK free={f0}% swap={s0}MiB", flush=True)

    env = dict(os.environ)
    env.update({
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
        "OMP_NUM_THREADS": "1",
        "C30E_RES_CPU_MIB": str(args.cpu_mib),
        "C30E_RES_MAP_MIB": str(args.map_mib),
        "C30E_RES_ELEMS": str(args.elems),
        "C30E_RES_ITERS": str(args.iters),
        "C30E_RES_TOUCH": str(args.touch),
    })
    with tempfile.TemporaryDirectory(prefix="c30e-res-") as tmp:
        tmp = Path(tmp)
        obj = args.object or tmp / "backend.o"
        if not args.object:
            run(["clang++", "-std=gnu++17", "-fobjc-arc", "-O1",
                 "-Wno-deprecated-declarations", "-c", BACKEND, "-o", obj],
                env=env, timeout=180)
        result["provenance"]["backend_object_sha256"] = digest(obj)
        exe = tmp / "c30e_e1_resource_phases"
        run(["clang", "-O1", "-Wno-deprecated-declarations", FIXTURE, obj,
             "-framework", "Metal", "-framework", "Foundation", "-lc++", "-o", exe],
            env=env, timeout=180)
        result["provenance"]["fixture_binary_sha256"] = digest(exe)
        result["provenance"]["clang"] = subprocess.run(
            ["clang", "--version"], capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
        (outdir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

        log = outdir / "fixture.log"
        observations = outdir / "memory.jsonl"
        memory = run_monitored([str(exe)], env=env, log=log, observations=observations,
                               arm="resource-fixture", timeout=args.timeout,
                               interval=args.memory_interval,
                               swap_growth=gate["swap_growth"],
                               swap_limit=gate.get("swap_limit"),
                               admission_swap=gate["admission_swap"], policy=gate)
        result["memory"] = memory
        result["phase_lines"] = log.read_text().splitlines()
        result["phases"] = [event for event in map(json.loads, observations.read_text().splitlines())
                            if event["kind"] == "phase"]
        result["exit"] = memory["exit"]
        result["elapsed_s"] = round(memory["elapsed_ns"] / 1e9, 2)
        result["stop"] = stop = memory["stop"]
        result["resource_after"] = {"free_pct": memory["after"].get("free"),
                                    "swap_mib": memory["after"].get("swap")}

        def end_line(name):
            return next((ln for ln in result["phase_lines"]
                         if ln.startswith(f"PHASE {name} end ")), None)

        def fields(line):
            return dict(re.findall(r"(\w+)=(\S+)", line or ""))

        reg, first, repeat = (fields(end_line(n)) for n in
                              ("registration", "registered_read", "registered_read_repeat"))
        diffs = []
        for f in (first, repeat):
            try:
                diffs.append(float(f.get("cpu_abs_diff", "nan")))
            except ValueError:
                diffs.append(float("nan"))
        read_ok = all(f.get(k) == v for f in (first, repeat)
                      for k, v in (("ok", "1"), ("registered", "1"),
                                   ("in_range", "1"), ("finite", "1"), ("nonzero", "1")))
        result["validation"] = {
            "registration_ok": bool(reg and reg.get("registered") == "1"
                                    and reg.get("ranges") == "2"),
            "registered_read_ok": bool(read_ok),
            "cpu_abs_diff": diffs,
            "diffs_finite": all(math.isfinite(d) for d in diffs),
            "swap_delta_mib": (None if result["resource_after"]["swap_mib"] is None
                               else round(result["resource_after"]["swap_mib"] -
                                          memory["baseline"]["swap"], 2)),
        }
        result["validation"]["valid"] = bool(
            result["exit"] == 0 and stop is None and result["admission"]["ok"]
            and result["validation"]["registration_ok"]
            and result["validation"]["registered_read_ok"]
            and result["validation"]["diffs_finite"])
        (outdir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"FIXTURE EXIT={result['exit']} stop={stop} "
              f"after={result['resource_after']}", flush=True)
        print(f"VALIDATION valid={result['validation']['valid']} "
              f"registered_read={result['validation']['registered_read_ok']} "
              f"cpu_abs_diff={diffs}", flush=True)
    print(f"Evidence: {outdir}", flush=True)
    return 0 if result.get("validation", {}).get("valid") else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"resource runner failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
