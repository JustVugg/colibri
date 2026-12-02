"""Publish private helper qualification, retaining the original checker HOLD."""
import difflib
import json
from pathlib import Path

from analyze_v4_closure import sha
from continue_c_regression import valid_pe
from run_regression import OUT


def main():
    target = OUT / "V4-helper-summary.json"
    assert not target.exists()
    original_path = OUT / "V4-helper-qualification-results.json"
    raw = json.loads(original_path.read_text())
    result_path = OUT / "V4-helper-continuation-results.json"
    result = json.loads(result_path.read_text())
    assert not raw["complete"] and result["complete"] and all(result["stages"].values())
    private = Path(result["private_directory"])
    c = private / "c"
    closure = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
    plan = json.loads((OUT / "V4-helper-qualification-plan.json").read_text())
    changed = sorted(name for name, digest in {**closure["native_input_seals"], **closure["source_seals"]}.items()
                     if sha(c / name) != digest)
    assert changed == ["Makefile", "Makefile.deepseek-v4", "deepseek_v4.c"]
    assert all(sha(c / name) == digest for name, digest in result["artifact_sha256"].items())
    assert valid_pe((c / "helper-check.exe").read_bytes())
    # Publish an apply-able private proposal, including its actual compiled fixture.
    patch = raw["candidate_patch"] + "".join(difflib.unified_diff(
        [], (c / "tests/test_v4_layer_gpu_helpers.c").read_text().splitlines(True),
        fromfile="/dev/null", tofile="b/c/tests/test_v4_layer_gpu_helpers.c"))
    patch_path = OUT / "V4-helper-private-candidate.patch"
    patch_path.write_text(patch, encoding="utf-8")
    summary = {
        "id": "CASCADE-V4-HELPER-SUMMARY-001", "raw_negative_sha256": sha(original_path),
        "continuation_sha256": sha(result_path), "private_candidate_patch_sha256": sha(patch_path),
        "decision": result["decision"], "original_checker_HOLD_retained": True,
        "scope": "Private two-accessor packaging, exact object symbols, preprocessed resident ownership, original-body CPU oracle, child Make stand-in dependency checks and static parent request/link membership. No parent link or resident object/engine build executed.",
        "stages": result["stages"], "behavior": result["behavior"],
        "helper_nm": result["helper_nm"], "fake_make_compile_counts": result["fake_make_compile_counts"],
        "parent_request_and_link_static_membership_count": result["parent_helper_request_and_link_occurrences"],
        "original_objects_unchanged": result["original_objects_unchanged"],
        "changed_original_private_inputs": changed,
        "private_native_input_preservation_verified_after_execution": True,
        "valid_x86_64_PE": True,
        "total_preprocess_commands": raw["preprocess_commands"] + result["preprocess_commands"],
        "total_compilations": raw["compilations"] + result["compilations"],
        "total_links": raw["links"] + result["links"],
        "total_helper_runs": raw["native_helper_runs"] + result["native_helper_runs"],
        "total_fake_make_commands": raw["fake_make_commands"] + result["fake_make_commands"],
        "initial_executor_wall_s": raw["wall_s"], "continuation_executor_wall_s": result["wall_s"],
        "sum_nonoverlapping_executor_wall_s": raw["wall_s"] + result["wall_s"],
        "cost_scope": "Executor walls only, not calendar/development time; nested command times not additive. Functional evidence, not inference speed.",
        "remaining_original_unresolved_names": plan["nine_separate_original_unresolved_names"],
        "native_regression_execution_credit": 0, "GPU_jobs": 0, "default_changed": False,
        "repository_native_source_changed": False, "installed_changed": False,
        "reviewed_integration": False, "full_regression_retries": 0,
        "G5": "HOLD; nine other V4 names, original Python negatives, partial G3 and actual-recipient qualification remain open"}
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
