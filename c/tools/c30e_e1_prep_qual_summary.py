#!/usr/bin/env python3
"""Finalize the C30e qualification capture evidence manifest without re-running anything."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path("/Users/creemac/colibri/colibri")
outdir = Path(sys.argv[1])
manifest = json.loads((outdir / "manifest.json").read_text())
sys.path.insert(0, str(REPO))
from c.tools.c30e_e1_memory import DarwinMemory

native = DarwinMemory()
try:
    final = native.host()
finally:
    native.close()

ps = subprocess.run(["ps", "-axo", "pid,ppid,etime,command"],
                    capture_output=True, text=True, timeout=10).stdout
needles = ("qwen36", "c30e_e1_", "brewer", "serve_one_turn", "llama")
stale = [ln.strip() for ln in ps.splitlines()
         if any(n in ln for n in needles) and "ps -axo" not in ln]
status = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=all"],
                        cwd=REPO, capture_output=True, text=True, check=True,
                        timeout=10).stdout
st1 = {"entries": len(status.splitlines()), "sha256": hashlib.sha256(status.encode()).hexdigest()}

u = manifest["arms"]["unittest"]
e = manifest["arms"]["offline_validator_evidence"]
u_mem, e_mem = u["memory"], e["memory"]
ev = manifest.get("evidence") or json.loads(
    [ln for ln in e["stdout"].splitlines() if ln.startswith("{")][-1])
manifest["evidence"] = ev


def ok(m):
    return m["exit"] == 0 and m["stop"] is None and \
        m["baseline"].get("free") is not None and \
        m["after"].get("free") is not None and m["after"].get("swap") is not None


def j(obj):
    return obj.get("json") or {}


checks = {
    "admission_open": manifest["admission"]["ok"],
    "unittest_exit_zero_no_stop": ok(u_mem),
    "unittest_ran_one_test_ok": "Ran 1 test" in u["stdout"] and "\nOK" in u["stdout"],
    "evidence_arm_exit_zero_no_stop": ok(e_mem),
    "runtime_within_30s": all(m["elapsed_ns"] / 1e9 <= 30 for m in (u_mem, e_mem)),
    "swap_growth_within_256mib": all(
        m["after"]["swap"] - m["baseline"]["swap"] <= 256 for m in (u_mem, e_mem)),
    "exclusive_creation": ev["first_write_rc"] == 0 and ev["exclusive_rewrite_rc"] not in (0, None),
    "second_distinct_write": ev["second_write_rc"] == 0,
    "storage_preflight": j(ev["preflight_third"]).get("storage_admissible") is True,
    "canonical_coverage": all(j(ev[k]).get("complete") is True and j(ev[k]).get("records") == 18
                              for k in ("validate_first", "validate_second")),
    "repeatability_identical_hashes": ev["capture_sha256"] is not None and
        j(ev["validate_first"]).get("file_sha256") == j(ev["validate_second"]).get("file_sha256"),
    "distinct_file_compare_pass": ev["compare_distinct"]["rc"] == 0 and
        j(ev["compare_distinct"]).get("byte_identical") is True,
    "same_file_compare_rejected": ev["compare_same"]["rc"] != 0 and
        "distinct capture" in str(j(ev["compare_same"]).get("error")),
    "altered_payload_detected": ev["compare_altered"]["rc"] != 0 and
        "repeatability mismatch" in str(j(ev["compare_altered"]).get("error")) and
        ev["altered_sha256"] != ev["capture_sha256"],
    "owned_group_cleanup": all(m["cleanup"].get("launched") and
                               not m["cleanup"].get("live_children_after_signals") and
                               not m["stop"] for m in (u_mem, e_mem)),
    "workspace_unchanged": manifest["workspace_before"] == st1,
}
manifest["resource_after"] = dict(final)
manifest["competing_processes_after"] = stale
manifest["workspace_after"] = st1
manifest["checks"] = checks
manifest["all_checks_pass"] = all(checks.values())
manifest["cleanup"] = {
    "owned_processes_terminated": all(m["cleanup"].get("launched") and
                                      not m["cleanup"].get("live_children_after_signals")
                                      for m in (u_mem, e_mem)),
    "owned_pids": [m["cleanup"]["pid"] for m in (u_mem, e_mem)],
    "signals_sent": [m["cleanup"]["signals"] for m in (u_mem, e_mem)],
    "no_competing_inference_process": not stale,
    "evidence_retained_outside_checkout": str(outdir),
}
(outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print(json.dumps({"checks": checks, "all_checks_pass": manifest["all_checks_pass"],
                  "cleanup": manifest["cleanup"],
                  "resource_after": {"free": final["free"], "swap_mib": final["swap"]}},
                 sort_keys=True, indent=2))
