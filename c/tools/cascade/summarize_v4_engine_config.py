"""Seal post-run owner comparisons and reviewable private source-only patch."""
import json
from pathlib import Path

from analyze_v4_closure import sha, nm_symbols
from continue_c_regression import valid_pe
from run_regression import ROOT, OUT


def main():
    target = OUT / "V4-engine-config-summary.json"
    assert not target.exists(), "No overwrite"
    result_path = OUT / "V4-engine-config-qualification-results.json"
    result = json.loads(result_path.read_text())
    assert result["complete"] and all(result["stages"].values())
    private = Path(result["private_directory"])
    for name, digest in result["artifact_sha256"].items():
        assert sha(private / name) == digest
    old_defs, old_undefined = nm_symbols(result["original_runtime_nm"])
    new_defs, new_undefined = nm_symbols(result["candidate_runtime_nm"])
    assert old_defs == new_defs and old_undefined == new_undefined
    assert valid_pe((private / "candidate/engine-check.exe").read_bytes())
    assert (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8") == (
        private / "baseline/deepseek_v4.c").read_text(encoding="utf-8")
    patch_path = OUT / "V4-engine-config-private-candidate.patch"
    patch_path.write_text(result["candidate_patch"], encoding="utf-8")
    summary = {
        "id": "CASCADE-V4-ENGINE-CONFIG-SUMMARY-001",
        "result_sha256": sha(result_path), "plan_sha256": result["plan_sha256"],
        "private_patch_sha256": sha(patch_path), "decision": result["decision"],
        "owner_project_symbol_tables_equal": result["owner_project_symbol_tables_equal"],
        "owner_all_defined_names_equal": old_defs == new_defs,
        "owner_all_undefined_sets_equal": old_undefined == new_undefined,
        "owner_undefined_count": len(old_undefined),
        "helper_nm": result["helper_nm"], "behavior": result["behavior"],
        "remaining_original_symbol_union": result["recomputed_original_unresolved_after_object_union"],
        "scope": "Private unchanged accessor with actual original/candidate RUNTIME objects and CPU identity/non-mutation oracle; no production link/engine execution or Make integration",
        "compile_commands": result["compile_commands"], "preprocess_commands": result["preprocess_commands"],
        "nm_commands": result["nm_commands"], "links": result["links"],
        "native_helper_runs": result["native_helper_runs"], "executor_wall_s": result["wall_s"],
        "cost_scope": "Nested command times not additive; engineering qualification, not inference performance",
        "all_other_original_inputs_unchanged": result["all_other_original_inputs_unchanged"],
        "original_objects_unchanged": result["original_objects_unchanged"],
        "layer_head_reused_without_rerun": True, "valid_x86_64_fixture_PE": True,
        "repository_native_source_changed": False, "integrated": False, "installed_changed": False,
        "native_regression_inventory_execution_credit": 0, "full_regression_retries": 0,
        "GPU_jobs": 0, "old_negatives_waived": False,
        "remaining_integration_blockers": ["layer-helper fixture/Make oracle gate",
            "shared scratch consumer helper prerequisite", "layer-resident owner-codegen qualification"],
        "G5": "HOLD; seven original union names, native/Python/model/G3/recipient gaps remain"}
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
