"""Seal/review private hybrid outcome without running any worker again."""
import json
from pathlib import Path

from analyze_v4_closure import sha, nm_symbols
from continue_c_regression import valid_pe
from qualify_v4_hybrid_state import split_source
from run_regression import ROOT, OUT


def main():
    target = OUT / "V4-hybrid-state-summary.json"
    assert not target.exists(), "No overwrite"
    result_path = OUT / "V4-hybrid-state-qualification-results.json"
    r = json.loads(result_path.read_text())
    assert r["complete"] and all(r["stages"].values())
    private = Path(r["private_directory"])
    for name, digest in r["artifact_sha256"].items():
        assert sha(private / name) == digest
    scope = json.loads((OUT / "V4-hybrid-state-scope.json").read_text())
    plan = json.loads((OUT / "V4-hybrid-state-qualification-plan.json").read_text())
    original = (private / "baseline/deepseek_v4.c").read_text(encoding="utf-8")
    candidate = (private / "candidate/deepseek_v4.c").read_text(encoding="utf-8")
    assert candidate == split_source(original, scope, plan["implementation"]["shared_guard"])
    assert (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8") == original
    old_defs, old_u = nm_symbols(r["owner_nm"]["original"])
    new_defs, new_u = nm_symbols(r["owner_nm"]["candidate"])
    assert old_defs == new_defs and old_u == new_u
    assert len(r["profiles"]) == len({(p["cell"], p["profile_id"]) for p in r["profiles"]}) == 24
    for name in ("T1D0.exe", "T1D1.exe"):
        assert valid_pe((private / "candidate" / name).read_bytes())
    patch_path = OUT / "V4-hybrid-state-private-candidate.patch"
    patch_path.write_text(r["candidate_patch"], encoding="utf-8")
    engine = json.loads((OUT / "V4-engine-config-summary.json").read_text())
    summary = {
        "id": "CASCADE-V4-HYBRID-STATE-SUMMARY-001", "result_sha256": sha(result_path),
        "plan_sha256": r["plan_sha256"], "private_patch_sha256": sha(patch_path),
        "candidate_source_sha256_sealed_after_execution": sha(private / "candidate/deepseek_v4.c"),
        "decision": r["decision"], "owner_all_defined_names_equal": True,
        "owner_all_undefined_sets_equal": True, "owner_undefined_count": len(old_u),
        "helper_cells": {name: {key: row[key] for key in
            ("GPU_TIER", "DUAL_EXPERT_LOADER", "definitions", "undefined", "object_sha256")}
            for name, row in r["cells"].items()},
        "fresh_process_cases": len(r["profiles"]), "total_checks": r["total_checks"],
        "case_coverage": {cell: [p["profile_id"] for p in r["profiles"] if p["cell"] == cell]
                          for cell in ("T1D0", "T1D1")},
        "remaining_original_symbol_union": r["recomputed_original_symbol_union"],
        "preprocess_commands": r["preprocess_commands"], "compile_commands": r["compile_commands"],
        "nm_commands": r["nm_commands"], "links": r["links"],
        "native_selector_processes": r["native_selector_processes"],
        "executor_wall_s": r["wall_s"],
        "scope": "Private real selectors/storage, actual T1D1 owner objects, 2x2 helper visibility, two reference variants and cross-TU fresh-process CPU oracle. Not a production/full link, model or performance trial.",
        "cost_scope": "Nested times not additive; startup profiles are correctness cases, not timing replicates or model workload blocks",
        "qualified_artifacts_reused_without_retest": ["layer helper", "HEAD_CACHE", "engine-config helper"],
        "all_other_original_inputs_unchanged": r["all_other_original_inputs_unchanged"],
        "original_objects_unchanged": r["original_objects_unchanged"],
        "remaining_integration_blockers": engine["remaining_integration_blockers"],
        "repository_native_source_changed": False, "integrated": False, "installed_changed": False,
        "GPU_jobs": 0, "full_links": 0, "full_regression_retries": 0,
        "native_regression_inventory_execution_credit": 0, "old_negatives_waived": False,
        "G5": "HOLD; opaque indexer and integration/native/Python/G3/model/recipient gaps remain"}
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("id", "decision", "owner_all_defined_names_equal",
        "owner_all_undefined_sets_equal", "owner_undefined_count", "fresh_process_cases",
        "total_checks", "remaining_original_symbol_union", "executor_wall_s", "G5")}, indent=2))


if __name__ == "__main__":
    main()
