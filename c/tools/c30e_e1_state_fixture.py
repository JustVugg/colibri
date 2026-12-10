#!/usr/bin/env python3
"""Build and run the R1a native state-correctness fixture under the E1 monitor.

One model-free execution of ../tests/c30e_e1_state_correctness_fixture.c
against the current candidate sources, under the unchanged native fixture
pressure gate. No model, service, Metal or target binary is involved.
"""
import argparse
import json
import shlex
import subprocess
from pathlib import Path

from c30e_e1_memory import run_monitored
from c30e_e1_resource_runner import digest, free_pct, git_head, swap_mib
import c30e_e1_resource_policy as resource_policy

REPO = Path(__file__).resolve().parents[2]
OMP = Path("/opt/homebrew/opt/libomp").resolve()
FIXTURE_SRC = "c/tests/c30e_e1_state_correctness_fixture.c"
EXPECTED_LINES = [
    "STATE dn-headed-exact PASS",
    "STATE dn-scalar-out-exact PASS",
    "STATE dn-block-serial-exact PASS",
    "STATE kv-growth-1024-to-1536 PASS",
    "STATE pcache-exact-restore PASS",
    "STATE pcache-wrong-ids-cold-reset PASS",
    "STATE pcache-bad-hash-cold-reset PASS",
    "STATE pcache-truncated-cold-reset PASS",
    "STATE pcache-wrong-shape-cold-reset PASS",
    "STATE all PASS",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="new directory outside the checkout")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REPO):
        parser.error("--out must be outside the checkout")
    if not (OMP / "include/omp.h").is_file():
        parser.error("Homebrew libomp is required")
    out.mkdir(parents=True, exist_ok=False)
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "OMP_NUM_THREADS": "1",
           "Q36_E1_ACCOUNTING": "0"}

    def capture(*cmd):
        return subprocess.check_output(cmd, cwd=REPO, env=env, text=True, timeout=10).strip()

    free, swap = free_pct(), swap_mib()
    processes = capture("ps", "-axo", "pid,comm")
    stale = [line for line in processes.splitlines()
             if Path(line.strip().split(maxsplit=1)[-1]).name.startswith(
                 ("qwen36", "c30e-e1-state-correctness"))]
    with resource_policy.pressure_observation() as observation:
        gate, selection = resource_policy.select(
            "fixture", lambda: {"free": free_pct(), "swap": swap_mib()}, observation)
        selected_pressure = observation.state
    admitted = gate is not None and not stale
    manifest = {
        "fixture": "R1a native state correctness (model-free)",
        "base_git_head": git_head(),
        "admission": {"ok": admitted, "free_pct": free, "swap_mib": swap, "stale": stale,
                      "policy": selection, "pressure_state": selected_pressure},
        "environment": env,
        "tracked_diff": "source.patch",
        "clang": capture("clang", "--version"),
        "sdk": capture("xcrun", "--sdk", "macosx", "--show-sdk-version"),
        "os": capture("sw_vers"),
        "arch": capture("uname", "-m"),
    }
    (out / "source.patch").write_bytes(subprocess.check_output(
        ["git", "diff", "--binary", "HEAD"], cwd=REPO, env=env, timeout=10))
    result = out / "result.json"

    def save():
        result.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    save()
    if not admitted:
        raise SystemExit(f"fixture admission denied: {manifest['admission']}")
    exe = out / "c30e-e1-state-correctness"
    commands = [
        ["clang", "-O1", "-Wno-deprecated-declarations",
         "-Xpreprocessor", "-fopenmp", "-I" + str(OMP / "include"),
         "-MMD", "-MF", str(out / "fixture.d"),
         FIXTURE_SRC,
         "-Wl,-dead_strip", "-L" + str(OMP / "lib"), "-lomp",
         "-framework", "Accelerate", "-lc++", "-lm", "-o", str(exe)],
    ]
    manifest["commands"] = commands
    save()
    with (out / "build.log").open("x") as log:
        for cmd in commands:
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=180)
    inputs = {OMP / "lib/libomp.dylib", Path(__file__).resolve(),
              REPO / "c/tools/c30e_e1_memory.py", REPO / "c/tools/c30e_e1_resource_runner.py",
              REPO / "c/tools/c30e_e1_resource_policy.py"}
    dependencies = (out / "fixture.d").read_text().replace("\\\n", " ").split(": ", 1)[1]
    inputs.update(REPO / name for name in shlex.split(dependencies))
    manifest["input_sha256"] = {str(p): digest(p) for p in sorted(inputs)}
    manifest["runtime_libraries"] = capture("otool", "-L", str(exe))
    manifest["build_sha256"] = {p.name: digest(p) for p in
                                 (exe, out / "fixture.d", out / "build.log", out / "source.patch")}
    save()

    log, observations = out / "fixture.log", out / "memory.jsonl"
    manifest["launch"] = [str(exe), str(out)]
    manifest["contract"] = {"timeout_s": 30, "interval_s": 0.5,
                            "admission_swap_mib": gate["admission_swap"],
                            "max_swap_growth_mib": gate["swap_growth"],
                            "policy": gate["name"]}
    save()
    memory = run_monitored(manifest["launch"], env=env, log=log, observations=observations,
                           arm="iq2-state-correctness-fixture", timeout=30,
                           swap_growth=gate["swap_growth"], swap_limit=gate.get("swap_limit"),
                           admission_swap=gate["admission_swap"], policy=gate)
    lines = [line for line in log.read_text().splitlines() if line.startswith("STATE ")]
    manifest["memory"], manifest["state_lines"] = memory, lines
    manifest["run_sha256"] = {p.name: digest(p) for p in (log, observations)}
    manifest["valid"] = (memory["exit"] == 0 and memory["stop"] is None and
                         lines == EXPECTED_LINES and
                         memory["cleanup"].get("children_before_cleanup") == [] and
                         memory["cleanup"].get("live_children_after_signals") == [] and
                         memory["cleanup"].get("signals") == [] and
                         all(digest(Path(p)) == sha for p, sha in manifest["input_sha256"].items()) and
                         all(digest(out / p) == sha for p, sha in manifest["build_sha256"].items()))
    save()
    print("\n".join(lines))
    print(f"VALID={manifest['valid']} evidence={out}")
    return 0 if manifest["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
