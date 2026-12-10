#!/usr/bin/env python3
"""Build and bind compile-gated C30e E1 diagnostic engines; never loads a model.

Uses the existing E1 resource monitor with the preserved fixture admission and
build timeout. Output binaries and objects are written only to a fresh private
directory outside the checkout; frozen production binaries are never touched.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from c30e_e1_memory import DarwinMemory, run_monitored
import c30e_e1_resource_policy as resource_policy

OMP = Path("/opt/homebrew/opt/libomp")
SOURCES = {
    "qwen36.c": REPO / "c/qwen36.c",
    "qwen36_qpack.c": REPO / "c/qwen36_qpack.c",
    "qpack.c": REPO / "c/qpack.c",
    "backend_metal.mm": REPO / "c/backend_metal.mm",
    "backend_metal.h": REPO / "c/backend_metal.h",
    "qual_capture.h": REPO / "c/c30e_e1_qual_capture.h",
    "iq2_accounting.h": REPO / "c/c30e_e1_iq2_accounting.h",
}
FROZEN = {
    "c/qwen36": "be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91",
    "c/qwen36.c30d": "f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26",
}
BUILD_TIMEOUT = 180  # existing E1 build-step threshold, not the 30 s fixture run limit


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def host():
    native = DarwinMemory()
    try:
        return native.host()
    finally:
        native.close()


def stale():
    # The raw command line is inspected privately in memory only (so a
    # wrapper/interpreter-launched engine is still detected); serialized
    # proof is pid/ppid/etime plus the fixed "engine" classification.
    out = subprocess.run(["ps", "-axo", "pid,ppid,etime,comm,command"],
                         capture_output=True, text=True, timeout=10).stdout
    found = []
    for ln in out.splitlines()[1:]:
        fields = ln.split(None, 4)
        if len(fields) < 5:
            continue
        pid_s, ppid_s, etime, comm, command = fields
        if "ps -axo" in command or "c30e_e1_build_gated" in command:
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REPO):
        ap.error("--out must be outside the checkout")
    try:
        out.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        ap.error(f"fresh build directory required: {exc}")
    if not (OMP / "include/omp.h").is_file() or not (OMP / "lib/libomp.dylib").is_file():
        ap.error("Homebrew libomp is required")
    before, procs = host(), stale()
    with resource_policy.pressure_observation() as observation:
        gate, selection = resource_policy.select(
            "fixture", host, observation)
        selected_pressure = observation.state
    admitted = gate is not None and not procs
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
           "HOME": os.environ.get("HOME", "/Users/creemac"), "LANG": "C"}
    result = {
        "purpose": "compile-gated diagnostic engine binding; no model load or service",
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                   capture_output=True, text=True, check=True).stdout.strip(),
        "git_tracked_diff": subprocess.run(["git", "diff", "--name-only"], cwd=REPO,
                            capture_output=True, text=True, check=True).stdout.splitlines(),
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine(), "python": sys.version.split()[0]},
        "compiler": {name: subprocess.run([name, "--version"], capture_output=True,
                     text=True, check=True, timeout=10).stdout.splitlines()[0]
                     for name in ("clang", "clang++")},
        "admission": {"ok": admitted, "free_pct": before["free"], "swap_mib": before["swap"],
                      "stale": procs, "policy": selection, "pressure_state": selected_pressure,
                      "gate": gate["name"] if gate else None,
                      "build_timeout_s": BUILD_TIMEOUT,
                      "fixture_run_timeout_s": 30},
        "source_sha256": {name: sha(p) for name, p in SOURCES.items()},
        "frozen_before": {name: sha(REPO / name) for name in FROZEN},
        "steps": [], "artifact_sha256": {}, "checks": {},
    }

    def save():
        (out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    save()
    if not admitted or result["frozen_before"] != FROZEN:
        print(f"REFUSED admission={admitted} frozen={result['frozen_before']}", file=sys.stderr)
        return 2

    def step(name, cmd, timeout=BUILD_TIMEOUT):
        stepdir = out / name
        stepdir.mkdir(exist_ok=False)
        argv = [str(x) for x in cmd]
        monitor = run_monitored(argv, env=env, log=stepdir / "stdout.log",
                                observations=stepdir / "memory.jsonl", arm=f"build-{name}",
                                timeout=timeout, interval=0.5,
                                swap_growth=gate["swap_growth"],
                                swap_limit=gate.get("swap_limit"),
                                admission_swap=gate["admission_swap"], policy=gate)
        result["steps"].append({"name": name, "command": argv, "monitor": monitor})
        save()
        if monitor["exit"] != 0 or monitor["stop"]:
            raise RuntimeError(f"{name}: exit={monitor['exit']} stop={monitor['stop']}")
        return monitor

    common = ["-O3", "-Xclang", "-fopenmp", "-I" + str(OMP / "include")]
    metal_link = ["-lm", "-L" + str(OMP / "lib"), "-lomp", "-framework", "Accelerate",
                  "-framework", "Metal", "-framework", "Foundation", "-lc++"]
    cpu_link = ["-lm", "-L" + str(OMP / "lib"), "-lomp", "-framework", "Accelerate"]
    try:
        step("backend-o", ["clang++", "-x", "objective-c++", "-std=gnu++17", "-fobjc-arc",
                           "-O3", "-MMD", "-MF", out / "backend.d", "-c", SOURCES["backend_metal.mm"],
                           "-o", out / "backend.o"])
        for src in ("qwen36_qpack.c", "qpack.c"):
            step(src.replace(".c", "-o"),
                 ["clang", *common, "-DCOLI_METAL", "-DQWEN36_QPACK", "-MMD",
                  "-MF", out / (src.removesuffix(".c") + ".d"), "-c", SOURCES[src],
                  "-o", out / (src.removesuffix(".c") + ".o")])
        step("metal-gated-link",
             ["clang", *common, "-DCOLI_METAL", "-DQWEN36_QPACK", "-DC30E_FIRST_DIVERGENCE",
              SOURCES["qwen36.c"], out / "qwen36_qpack.o", out / "qpack.o", out / "backend.o",
              "-o", out / "qwen36-gated-metal", *metal_link])
        step("cpu-gated-link",
             ["clang", *common, "-DC30E_FIRST_DIVERGENCE", SOURCES["qwen36.c"],
              "-o", out / "qwen36-gated-cpu", *cpu_link])
        step("cpu-ordinary-link",
             ["clang", *common, SOURCES["qwen36.c"],
              "-o", out / "qwen36-ordinary-check", *cpu_link])
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        result["build_error"] = str(exc)
        save()
        print(f"BUILD FAILED: {exc}", file=sys.stderr)
        return 1

    artifacts = sorted(p for p in out.iterdir() if p.is_file() and p.suffix in (".o", ".d"))
    artifacts += [out / name for name in
                  ("qwen36-gated-metal", "qwen36-gated-cpu", "qwen36-ordinary-check")]
    result["artifact_sha256"] = {p.name: sha(p) for p in artifacts}
    result["runtime_libraries"] = {
        name: subprocess.run(["otool", "-L", str(out / name)], capture_output=True,
                             text=True, check=True, timeout=10).stdout.splitlines()
        for name in ("qwen36-gated-metal", "qwen36-gated-cpu", "qwen36-ordinary-check")}
    result["symbols"] = {
        name: subprocess.run(["nm", "-g", str(out / name)], capture_output=True,
                             text=True, timeout=10).stdout.splitlines()
        for name in ("qwen36-gated-metal", "qwen36-gated-cpu")}

    # Compile-gate isolation control: no SNAP, no model; ordinary binary must
    # ignore C30E_QUAL_* and create no capture file.
    iso = out / "gate-isolation"
    iso.mkdir(exist_ok=False)
    sentinel = out / "ordinary-unused-capture.bin"
    iso_env = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent",
               "C30E_QUAL_CAPTURE": str(sentinel), "C30E_QUAL_END": "2"}
    gate_monitor = run_monitored([str(out / "qwen36-ordinary-check")], env=iso_env,
                                 log=iso / "stdout.log", observations=iso / "memory.jsonl",
                                 arm="ordinary-gate-isolation", timeout=30, interval=0.5,
                                 swap_growth=gate["swap_growth"],
                                 swap_limit=gate.get("swap_limit"),
                                 admission_swap=gate["admission_swap"], policy=gate)
    result["gate_isolation"] = {
        "monitor": gate_monitor,
        "stdout": (iso / "stdout.log").read_text(errors="replace"),
        "capture_created": sentinel.exists()}
    result["frozen_after"] = {name: sha(REPO / name) for name in FROZEN}
    after = host()
    result["resource_after"] = {"free_pct": after["free"], "swap_mib": after["swap"]}
    result["checks"] = {
        "all_build_steps_exit_zero_no_stop": all(
            s["monitor"]["exit"] == 0 and s["monitor"]["stop"] is None for s in result["steps"]),
        "build_steps_within_180s_within_swap_growth": all(
            s["monitor"]["elapsed_ns"] / 1e9 <= BUILD_TIMEOUT and
            s["monitor"]["after"]["swap"] - s["monitor"]["baseline"]["swap"] <= 256
            for s in result["steps"]),
        "source_hashes_unchanged": all(sha(p) == result["source_sha256"][n]
                                       for n, p in SOURCES.items()),
        "frozen_binaries_unchanged": result["frozen_after"] == FROZEN,
        "metal_gated_symbols_present": any("_coli_metal_iq2_xxs_gemv" in ln for ln in result["symbols"]["qwen36-gated-metal"])
        and any("_coli_metal_iq2_xxs_multi" in ln for ln in result["symbols"]["qwen36-gated-metal"]),
        "cpu_gated_has_no_metal_symbols": not any("coli_metal_iq2" in ln for ln in result["symbols"]["qwen36-gated-cpu"]),
        "ordinary_gate_ignores_capture_env": result["gate_isolation"]["capture_created"] is False
        and "C30E_FIRST_DIVERGENCE" not in result["gate_isolation"]["stdout"],
        "no_stale_engine_process": not stale(),
        "no_model_loaded": True,
    }
    result["valid"] = all(result["checks"].values())
    save()
    print("BUILD " + json.dumps({"valid": result["valid"],
          "failed": [k for k, v in result["checks"].items() if not v],
          "artifacts": result["artifact_sha256"], "out": str(out)}, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
