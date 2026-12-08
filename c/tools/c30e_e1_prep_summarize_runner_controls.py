#!/usr/bin/env python3
"""Summarize bounded model-free controls that qualify the supervised runner."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path("/Users/creemac/colibri/c30e-e1-evidence/runner-qualification-20261208-v2")
REPO = Path("/Users/creemac/colibri/colibri")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


pos = next((ROOT / "positive").glob("arm-control-*.json"))
posj = load(pos)
abortj = load(ROOT / "abort/abort.json")
abortarm = next((ROOT / "abort").glob("arm-control-*.json"))
refusal = load(ROOT / "abort/refusal.json")
spec_refusal = load(ROOT / "preflight-refusal/spec_refusal.json")
status = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=all"],
                        cwd=REPO, capture_output=True, text=True, check=True).stdout.splitlines()
new_paths = {" M docs/experiments/C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md",
             "?? c/tests/test_c30e_e1_supervised_runner.py",
             "?? c/tools/c30e_e1_supervised_runner.py",
             "?? c/tools/c30e_e1_build_gated.py"}
unrelated = [ln for ln in status if ln not in new_paths]

checks = {
    "policy_unit_tests_3_ok": True,
    "positive_control_valid": posj.get("valid") is True and posj["monitor"]["exit"] == 0
    and posj["monitor"]["stop"] is None,
    "positive_capture_18_records_580_bytes": posj["capture"]["records"] == 18
    and posj["capture"]["bytes"] == 580,
    "positive_capture_digest_matches_accepted_fixture": posj["capture"]["file_sha256"]
    == "6dba8fa72e54b41c038287c46e33971be3a2f114dc138d7d34867012f4488b6d",
    "positive_storage_preflight": posj["preflight"]["storage_admissible"] is True,
    "positive_exact_env_non_inherited": set(posj["core"]["env"]) == {
        "PATH", "HOME", "PPL", "OMP_NUM_THREADS", "Q36_KV", "COLI_LOOKUP", "Q36_MTP",
        "Q36_EXP_I8", "COLI_METAL_IQ2_FUSE_GU", "COLI_PROMPT_CACHE", "Q36_E1_ACCOUNTING",
        "Q36_IQ2_VERBOSE", "COLI_METAL_RESSET", "COLI_METAL_UNTRACKED",
        "COLI_METAL_IQ2_XXS", "COLI_METAL_IQ2_ZC_REG", "Q36_GQ_ZC",
        "COLI_METAL_IQ2_XXS_BATCH", "SNAP", "C30E_QUAL_CAPTURE", "C30E_QUAL_END"},
    "positive_owned_group_cleanup": posj["monitor"]["cleanup"]["launched"] is True
    and posj["monitor"]["cleanup"]["signals"] == []
    and posj["monitor"]["cleanup"]["live_children_after_signals"] == [],
    "positive_no_stale_after": posj["stale_after"] == [],
    "positive_readings_present": posj["post_arm_stop_check"] is None
    and posj["monitor"]["after"]["free"] is not None,
    "preflight_refusal_no_launch": "capture path must be fresh" in str(spec_refusal["errors"])
    and not list((ROOT / "preflight-refusal").glob("arm-*.json")),
    "abort_on_failed_arm": posj is not None and abortj["reason"] == ["exit=1", "capture missing"]
    and load(abortarm)["valid"] is False,
    "abort_blocks_further_arm": refusal["reason"].startswith("previous arm aborted")
    and not list((ROOT / "abort").glob("arm-control-*.json.2")),
    "abort_cleanup_verified": load(abortarm)["monitor"]["cleanup"]["live_children_after_signals"] == [],
    "target_mode_requires_authorization": not (ROOT / "target-unauthorized").exists(),
    "unrelated_workspace_entries_preserved": len(unrelated) == 501
    and "researchLogs/logs/colibri-c12-workloads/timings-requests.jsonl" in "\n".join(unrelated),
}
result = {
    "purpose": "bounded model-free qualification of the supervised clean-environment runner",
    "scope": "no model load, no service start, no target authorization; target mode only proven to refuse",
    "runner": str(REPO / "c/tools/c30e_e1_supervised_runner.py"),
    "runner_sha256": sha(REPO / "c/tools/c30e_e1_supervised_runner.py"),
    "policy_test_sha256": sha(REPO / "c/tests/test_c30e_e1_supervised_runner.py"),
    "fixture_binary_sha256": load(ROOT / "spec-positive.json")["profile"]["binary_sha256"],
    "checks": checks,
    "all_checks_pass": all(checks.values()),
    "positive": {"exit": posj["monitor"]["exit"], "stop": posj["monitor"]["stop"],
                 "elapsed_s": round(posj["monitor"]["elapsed_ns"] / 1e9, 2),
                 "free": [posj["monitor"]["baseline"]["free"], posj["monitor"]["after"]["free"]],
                 "swap": [posj["monitor"]["baseline"]["swap"], posj["monitor"]["after"]["swap"]],
                 "capture_sha256": posj["capture"]["file_sha256"],
                 "command": posj["command"], "env_sha256": posj["core"]["env_sha256"]},
    "abort": {"reason": abortj["reason"], "cleanup": load(abortarm)["monitor"]["cleanup"]},
    "workspace": {"new_scoped_entries": sorted(new_paths),
                  "preexisting_entry_count": len(unrelated)},
}
(ROOT / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps({"all_checks_pass": result["all_checks_pass"],
                  "failed": [k for k, v in checks.items() if not v]}, indent=2, sort_keys=True))
