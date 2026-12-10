#!/usr/bin/env python3
"""Build-free runner: one R3b privacy qualification execution under the E1
monitor (unchanged fixture pressure gate). The test itself is model-free:
stubbed transport, synthetic canaries, no server or credentials.
"""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from c30e_e1_memory import run_monitored
from c30e_e1_resource_runner import digest, free_pct, git_head, swap_mib
import c30e_e1_resource_policy as resource_policy

REPO = Path(__file__).resolve().parents[2]
TEST_SRC = "c/tests/c30e_e1_privacy_r3b_test.py"
EXPECTED_LINES = [
    "R3B production-sink PASS",
    "R3B qualification-writer PASS",
    "R3B process-evidence PASS",
    "R3B all PASS",
]
INPUTS = [
    "c/openai_server.py",
    "c/tests/c30e_e1_privacy_r3b_test.py",
    "c/tools/c30e_e1_supervised_runner.py",
    "c/tools/c30e_e1_build_gated.py",
    "c/tools/c30e_e1_resource_runner.py",
    "c/tools/c30e_e1_memory.py",
    "c/tools/c30e_e1_resource_policy.py",
    "c/tools/c30e_e1_privacy_fixture.py",
    "researchLogs/logs/colibri-c12-workloads/c30d_workload.py",
    "researchLogs/logs/colibri-c12-workloads/c30d_compare.py",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="new directory outside the checkout")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REPO):
        parser.error("--out must be outside the checkout")
    out.mkdir(parents=True, exist_ok=False)
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "OMP_NUM_THREADS": "1",
           "Q36_E1_ACCOUNTING": "0"}

    def capture(*cmd):
        return subprocess.check_output(cmd, cwd=REPO, env=env, text=True, timeout=10).strip()

    free, swap = free_pct(), swap_mib()
    # Admission stale proof: command lines are inspected privately in
    # memory; only pid plus a fixed classification is persisted.
    stale = []
    for line in capture("ps", "-axo", "pid,comm,command").splitlines()[1:]:
        fields = line.split(None, 2)
        if len(fields) < 3:
            continue
        pid_s, comm, command = fields
        if "ps -axo" in command:
            continue
        label = None
        if "qwen36" in comm or "qwen36" in command:
            label = "engine"
        elif "c30e-e1-privacy" in comm or "c30e-e1-privacy" in command:
            label = "privacy_fixture"
        if label:
            try:
                stale.append({"pid": int(pid_s), "class": label})
            except ValueError:
                continue
    with resource_policy.pressure_observation() as observation:
        gate, selection = resource_policy.select(
            "fixture", lambda: {"free": free_pct(), "swap": swap_mib()}, observation)
        selected_pressure = observation.state
    admitted = gate is not None and not stale
    manifest = {
        "fixture": "R3b production privacy (model-free)",
        "base_git_head": git_head(),
        "admission": {"ok": admitted, "free_pct": free, "swap_mib": swap, "stale": stale,
                      "policy": selection, "pressure_state": selected_pressure},
        "environment": env,
        "tracked_diff": "source.patch",
        "python": capture(sys.executable, "--version"),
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
    manifest["input_sha256"] = {str(REPO / p): digest(REPO / p) for p in INPUTS}
    manifest["build_sha256"] = {"source.patch": digest(out / "source.patch")}
    save()

    log, observations = out / "fixture.log", out / "memory.jsonl"
    manifest["launch"] = [sys.executable, TEST_SRC, str(out)]
    manifest["contract"] = {"timeout_s": 30, "interval_s": 0.5,
                            "admission_swap_mib": gate["admission_swap"],
                            "max_swap_growth_mib": gate["swap_growth"],
                            "policy": gate["name"]}
    save()
    memory = run_monitored(manifest["launch"], env=env, log=log, observations=observations,
                           arm="e1-privacy-r3b-fixture", timeout=30,
                           swap_growth=gate["swap_growth"], swap_limit=gate.get("swap_limit"),
                           admission_swap=gate["admission_swap"], policy=gate)
    lines = [line for line in log.read_text().splitlines() if line.startswith("R3B ")]
    manifest["memory"], manifest["r3b_lines"] = memory, lines
    manifest["run_sha256"] = {p.name: digest(p) for p in (log, observations)}
    manifest["valid"] = (memory["exit"] == 0 and memory["stop"] is None and
                         lines == EXPECTED_LINES and
                         memory["cleanup"].get("children_before_cleanup") == [] and
                         memory["cleanup"].get("live_children_after_signals") == [] and
                         memory["cleanup"].get("signals") == [] and
                         all(digest(Path(p)) == sha for p, sha in manifest["input_sha256"].items()))
    save()
    print("\n".join(lines))
    print(f"VALID={manifest['valid']} evidence={out}")
    return 0 if manifest["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
