"""Verify saved private link outputs and preservation; do not execute native code."""
import json
from pathlib import Path

from analyze_v4_closure import sha
from run_regression import OUT
from run_v4_exact_link import pe_amd64, undefined_projects


def main():
    target = OUT / "V4-exact-object-link-summary.json"
    assert not target.exists(), "No overwrite"
    raw_path = OUT / "V4-exact-object-link-results.json"
    r = json.loads(raw_path.read_text())
    plan_path = OUT / "V4-exact-object-link-plan.json"
    p = json.loads(plan_path.read_text())
    assert r["complete"] and r["plan_sha256"] == sha(plan_path)
    assert all(r["stages"].values()) and len(r["steps"]) == 4
    assert [s["exit_code"] for s in r["steps"]] == [0, 0, 1, 0]
    assert all(not s["timed_out"] and s["owned_job_closed"] for s in r["steps"])
    c = Path(r["private_directory"]) / "c"
    assert sha(c / "common-test.o") == r["test_object_sha256"]
    assert sha(c / "common-test.o.d") == r["test_depfile_sha256"]
    assert sha(c / "B-provider.exe") == r["B_executable_sha256"]
    assert pe_amd64(c / "B-provider.exe") and not (c / "A-original.exe").exists()
    for row in p["objects"]:
        assert sha(Path(row["source_path"])) == sha(c / row["copy_as"]) == row["sha256"]
    for name, digest in p["evidence_sha256"].items():
        assert sha(OUT / name) == digest
    base = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
    inputs = {**base["native_input_seals"], **base["source_seals"]}
    cache = Path(json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())["private_directory"]) / "c"
    assert all(sha(cache / n) == sha(c / n) == digest for n, digest in inputs.items())
    for step in r["steps"]:
        log = c.parent / (step["label"] + ".log")
        assert sha(log) == step["log_sha256"]
        assert log.read_text(encoding="utf-8") == step["output"]
    assert undefined_projects(r["steps"][2]["output"]) == p["arms"][0]["expected_project_undefined"]
    for row in p["tool_seals"] + p["runtime_link_input_seals"]:
        assert sha(Path(row["path"])) == row["sha256"]
    summary = {
        "id": "CASCADE-V4-EXACT-LINK-SUMMARY-001", "result_sha256": sha(raw_path),
        "plan_sha256": sha(plan_path), "driver_sha256": sha(Path(__file__)),
        "decision": r["decision"], "A_exit_code": 1,
        "A_project_undefined": r["A_project_undefined"], "B_exit_code": 0,
        "B_valid_x86_64_PE": True, "B_executable_sha256": r["B_executable_sha256"],
        "test_object_sha256": r["test_object_sha256"], "test_depfile_sha256": r["test_depfile_sha256"],
        "same_test_object_both_arms": True, "all24_original_provider_objects_unchanged": True,
        "all616_original_inputs_unchanged": True, "all_frozen_evidence_and_tools_unchanged": True,
        "strong_symbol_collisions": [], "test_compilations": 1, "nm_commands": 1,
        "link_commands": 2, "provider_rebuilds": 0, "native_runs": 0, "GPU_jobs": 0,
        "full_regression_retries": 0, "automatic_retries": 0,
        "executor_wall_s": r["wall_s"],
        "cost_scope": "Executor wall including identity/copy checks; nested command durations not additive; excludes development/calendar time, no inference gain measured",
        "command_results": [{k: s[k] for k in ("label", "exit_code", "timed_out", "owned_job_closed", "wall_s")} for s in r["steps"]],
        "scope": "Actual private test-link closure under captured Windows CPU LTO=0 flags only. Not repository-native wiring, runtime/numerical/cache/snapshot ABI or model transfer proof.",
        "old_negatives_unchanged": True, "old_negative_waived": False, "integrated": False,
        "native_regression_inventory_execution_credit": 0, "G5": "HOLD",
        "next": "Inspect the linked test harness side effects/fixture prerequisites and freeze one bounded private executable test only if supported; no runtime command released here. Parent integration and all earlier wiring/codegen/Python/G3/recipient gaps remain."}
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("id", "A_exit_code", "B_exit_code",
        "B_valid_x86_64_PE", "same_test_object_both_arms", "all24_original_provider_objects_unchanged",
        "all616_original_inputs_unchanged", "old_negatives_unchanged", "executor_wall_s", "native_runs", "G5")}, indent=2))


if __name__ == "__main__":
    main()
