#!/usr/bin/env python3
"""Isolated R2/R3a cache-diagnostic builds (preparation only).

Builds CPU and Metal diagnostic binaries with -DC30E_FIRST_DIVERGENCE
-DC30E_CACHE_QUAL into a fresh private directory outside the checkout,
under the unchanged fixture pressure gate. Also proves:
  * ordinary-source inertness: preprocessed qwen36.c with no diagnostic
    defines is byte-identical to the pre-diagnostic baseline commit
    (the ordinary candidate source path is unchanged), and
  * isolation: each diagnostic binary with a nonexistent SNAP exits
    nonzero creating no capture and no prompt-cache files (no model is
    loaded; this is a harness control, not a target launch).
Never touches the frozen production binaries.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from c30e_e1_memory import run_monitored  # noqa: E402
import c30e_e1_resource_policy as resource_policy  # noqa: E402
from c30e_e1_build_gated import stale  # noqa: E402

OMP = Path("/opt/homebrew/opt/libomp")
BASELINE = "9564cedb"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline", default=BASELINE,
                    help="pre-diagnostic commit for the inertness preprocess diff")
    args = ap.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REPO):
        ap.error("--out must be outside the checkout")
    out.mkdir(parents=True, exist_ok=False)
    result_path = out / "result.json"
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
           "HOME": os.environ.get("HOME", "/Users/creemac"), "LANG": "C"}
    before_stale = stale()
    from c30e_e1_build_gated import host
    before = host()
    with resource_policy.pressure_observation() as observation:
        gate, selection = resource_policy.select("fixture", host, observation)
        pressure_state = observation.state
    admitted = gate is not None and not before_stale
    result = {"purpose": "R2/R3a cache-diagnostic isolated builds; no model load",
              "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                         capture_output=True, text=True, check=True).stdout.strip(),
              "admission": {"ok": admitted, "free_pct": before["free"],
                            "swap_mib": before["swap"], "stale": before_stale,
                            "policy": selection, "pressure_state": pressure_state,
                            "gate": gate["name"] if gate else None},
              "steps": [], "checks": {}, "valid": False}
    (out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    def save():
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    if not admitted:
        print("REFUSED admission", file=sys.stderr)
        return 2

    def step(name, argv, timeout=300):
        stepdir = out / name
        stepdir.mkdir(exist_ok=False)
        argv = [str(x) for x in argv]
        mon = run_monitored(argv, env=env, log=stepdir / "stdout.log",
                            observations=stepdir / "memory.jsonl", arm=f"cachebuild-{name}",
                            timeout=timeout, interval=0.5,
                            swap_growth=gate["swap_growth"], swap_limit=gate.get("swap_limit"),
                            admission_swap=gate["admission_swap"], policy=gate)
        result["steps"].append({"name": name, "argv": argv, "monitor_exit": mon["exit"],
                                "monitor_stop": mon["stop"]})
        save()
        if mon["exit"] != 0 or mon["stop"]:
            raise RuntimeError(f"{name}: exit={mon['exit']} stop={mon['stop']}")
        return mon

    C = REPO / "c"
    common = ["-O3", "-Xclang", "-fopenmp", "-I" + str(OMP / "include")]
    diag = ["-DC30E_FIRST_DIVERGENCE", "-DC30E_CACHE_QUAL"]
    cpu_link = ["-lm", "-L" + str(OMP / "lib"), "-lomp", "-framework", "Accelerate"]
    metal_link = cpu_link + ["-framework", "Metal", "-framework", "Foundation", "-lc++"]
    try:
        step("backend-o", ["clang++", "-x", "objective-c++", "-std=gnu++17", "-fobjc-arc",
                           "-O3", "-MMD", "-MF", out / "backend.d", "-c", C / "backend_metal.mm",
                           "-o", out / "backend.o"])
        for src in ("qwen36_qpack.c", "qpack.c"):
            step(src.replace(".c", "-o"),
                 ["clang", *common, "-DCOLI_METAL", "-DQWEN36_QPACK", "-MMD",
                  "-MF", out / (src.removesuffix(".c") + ".d"), "-c", C / src,
                  "-o", out / (src.removesuffix(".c") + ".o")])
        step("cpu-diag-link", ["clang", *common, *diag, C / "qwen36.c",
                               "-o", out / "qwen36-cache-diag-cpu", *cpu_link])
        step("metal-diag-link", ["clang", *common, "-DCOLI_METAL", "-DQWEN36_QPACK",
                                 *diag, C / "qwen36.c", out / "qwen36_qpack.o",
                                 out / "qpack.o", out / "backend.o",
                                 "-o", out / "qwen36-cache-diag-metal", *metal_link])
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        result["build_error"] = type(exc).__name__
        save()
        print(f"BUILD FAILED: {type(exc).__name__}", file=sys.stderr)
        return 1

    result["artifact_sha256"] = {
        n: sha(out / n) for n in ("qwen36-cache-diag-cpu", "qwen36-cache-diag-metal")}
    result["source_sha256"] = {
        n: sha(REPO / p) for n, p in {
            "qwen36.c": "c/qwen36.c", "qual_capture.h": "c/c30e_e1_qual_capture.h",
            "backend_metal.mm": "c/backend_metal.mm"}.items()}

    # Ordinary inertness: preprocess current vs baseline source, no defines.
    baseline_src = subprocess.run(
        ["git", "show", f"{args.baseline}:c/qwen36.c"], cwd=REPO,
        capture_output=True, check=True).stdout
    (out / "qwen36-baseline.c").write_bytes(baseline_src)
    def preprocess(path):
        return subprocess.run(["clang", "-E", "-P", *common, "-I.", str(path)],
                              cwd=C, capture_output=True, timeout=300).stdout
    cur_pp = preprocess(C / "qwen36.c")
    base_pp = preprocess(out / "qwen36-baseline.c")
    result["ordinary_preprocess"] = {
        "baseline": args.baseline,
        "current_sha256": digest_bytes(cur_pp), "baseline_sha256": digest_bytes(base_pp),
        "identical": cur_pp == base_pp}
    result["checks"]["ordinary_preprocess_identical"] = cur_pp == base_pp

    # Isolation controls: nonexistent SNAP must fail before any capture or
    # cache file appears. A dummy ref.json (never read: tokenizer load from
    # the nonexistent SNAP fails first) satisfies the argv shape.
    dummy_ref = out / "control-ref.json"
    dummy_ref.write_text(json.dumps({"prompt_ids": [0] * 64, "full_ids": [0] * 66}))
    controls = {}
    for arm, binary in (("cpu", "qwen36-cache-diag-cpu"), ("metal", "qwen36-cache-diag-metal")):
        cdir = out / f"control-{arm}"
        cdir.mkdir()
        cenv = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": "/nonexistent",
                "SNAP": "/nonexistent-c30e-cache-control-snap",
                "OMP_NUM_THREADS": "1", "Q36_E1_ACCOUNTING": "1",
                "COLI_PROMPT_CACHE": "1", "COLI_PROMPT_CACHE_MIN": "64",
                "COLI_PROMPT_CACHE_DIR": str(cdir / "promptcache"),
                "C30E_CACHE_QUAL": "cold_on",
                "C30E_CACHE_QUAL_PRE": str(cdir / "pre.bin"),
                "C30E_CACHE_QUAL_END65": str(cdir / "end65.bin"),
                "C30E_CACHE_QUAL_END66": str(cdir / "end66.bin"),
                "C30E_QUAL_CAPTURE": str(cdir / "pre.bin"), "C30E_QUAL_END": "64"}
        try:
            mon = run_monitored([str(out / binary), "16", "4", str(dummy_ref)],
                                env=cenv, log=cdir / "control.log",
                                observations=cdir / "memory.jsonl",
                                arm=f"cache-iso-{arm}", timeout=30, interval=0.5,
                                swap_growth=gate["swap_growth"],
                                swap_limit=gate.get("swap_limit"),
                                admission_swap=gate["admission_swap"], policy=gate)
            created = sorted(str(p.relative_to(cdir)) for p in cdir.rglob("*")
                             if p.is_file() and p.name not in ("control.log", "memory.jsonl"))
            controls[arm] = {"exit": mon["exit"], "stop": mon["stop"],
                             "created_capture_or_cache": created}
            result["checks"][f"{arm}_isolation_no_capture"] = \
                mon["exit"] not in (0, None) and mon["stop"] is None and not created
        except Exception as exc:  # fixed diagnostic only
            controls[arm] = {"error": type(exc).__name__}
            result["checks"][f"{arm}_isolation_no_capture"] = False
    result["isolation_controls"] = controls
    result["checks"]["all_build_steps_ok"] = all(
        s["monitor_exit"] == 0 and s["monitor_stop"] is None for s in result["steps"])
    result["checks"]["no_stale_after"] = not stale()
    result["valid"] = all(result["checks"].values())
    save()
    print(json.dumps({"valid": result["valid"], "checks": result["checks"],
                      "artifacts": result["artifact_sha256"]}, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
