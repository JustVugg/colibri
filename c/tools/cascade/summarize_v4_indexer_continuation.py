"""Independent saved-symbol union replay; no build, link or native test."""
import json
from pathlib import Path

from analyze_v4_closure import sha, nm_symbols
from run_regression import OUT
from run_v4_head_closure import project


def main():
    target = OUT / "V4-indexer-continuation-summary.json"
    assert not target.exists()
    result_path = OUT / "V4-indexer-continuation-results.json"
    result = json.loads(result_path.read_text())
    assert result["complete"] and all(result["stages"].values())
    plan_path = OUT / "V4-indexer-continuation-plan.json"
    plan = json.loads(plan_path.read_text())
    assert result["plan_sha256"] == sha(plan_path)
    old_path = OUT / "V4-indexer-closure-results.json"
    old = json.loads(old_path.read_text())
    assert not old["complete"] and sha(old_path) == result["raw_negative_sha256"]
    for directory, obj, digest, dep_digest in (
        (Path(old["private_directory"]) / "c", "indexer.o",
         old["objects"]["indexer"]["object_sha256"], old["objects"]["indexer"]["depfile_sha256"]),
        (Path(result["private_directory"]) / "c", "compressor.o", result["object_sha256"], result["depfile_sha256"])):
        assert sha(directory / obj) == digest and sha(directory / (obj + ".d")) == dep_digest
    base = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
    defined = set().union(*(set(row["definitions"]) for row in base["object_rows"]))
    required = set().union(*(set(row["undefined"]) for row in base["object_rows"]))
    texts = []
    for name, key in (("V4-helper-summary.json", "helper_nm"),
                      ("V4-head-cache-closure-results.json", "nm_stdout"),
                      ("V4-engine-config-summary.json", "helper_nm")):
        texts.append(json.loads((OUT / name).read_text())[key])
    hybrid = json.loads((OUT / "V4-hybrid-state-qualification-results.json").read_text())
    texts += [hybrid["cells"]["T1D1"]["nm"], old["objects"]["indexer"]["nm"], result["compressor_nm"]]
    for text in texts:
        d, u = nm_symbols(text)
        assert not (project(d) & project(defined))
        defined.update(d)
        required.update(u)
    assert not project(required - defined)
    summary = {
        "id": "CASCADE-V4-INDEXER-CONTINUATION-SUMMARY-001",
        "result_sha256": sha(result_path), "plan_sha256": sha(plan_path),
        "raw_negative_sha256": sha(old_path),
        "decision": result["decision"], "original_export_prediction_HOLD_retained": True,
        "corrected_source_derived_indexer_export_count": len(plan["corrected_indexer_exports"]),
        "measured_admission_names": result["measured_admission_names"],
        "compressor_project_exports": result["compressor_project_exports"],
        "recomputed_project_symbol_union": [],
        "new_project_export_collisions": [],
        "nonproject_union_not_link_verified": result["nonproject_union_not_link_verified"],
        "indexer_object_sha256": old["objects"]["indexer"]["object_sha256"],
        "indexer_depfile_sha256": old["objects"]["indexer"]["depfile_sha256"],
        "compressor_object_sha256": result["object_sha256"],
        "compressor_depfile_sha256": result["depfile_sha256"],
        "indexer_rebuilds": 0, "indexer_nm_reruns": 0,
        "new_compile_commands": result["compile_commands"], "new_nm_commands": result["nm_commands"],
        "continuation_executor_wall_s": result["wall_s"],
        "original_stopped_executor_wall_s": old["wall_s"],
        "sum_nonoverlapping_executor_wall_s": old["wall_s"] + result["wall_s"],
        "cost_scope": "Executor walls, not development/calendar time; nested command times not additive, no inference measurement",
        "all_copied_inputs_unchanged": result["all_copied_inputs_unchanged"],
        "original_objects_unchanged": result["original_objects_unchanged"],
        "raw_negative_unchanged": result["raw_negative_unchanged"],
        "scope": "Project-symbol-only closure of 18 retained objects plus six identity-checked private/unchanged providers; no actual link or library/numerical/cache/snapshot/model qualification",
        "links": 0, "native_runs": 0, "GPU_jobs": 0, "full_regression_retries": 0,
        "native_regression_inventory_execution_credit": 0,
        "integrated": False, "installed_changed": False, "old_negative_waived": False,
        "G5": "HOLD; actual link, integration blockers, native/Python/G3/model/recipient qualification remain open"}
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("id", "decision",
        "original_export_prediction_HOLD_retained", "corrected_source_derived_indexer_export_count",
        "new_compile_commands", "new_nm_commands", "indexer_rebuilds", "indexer_nm_reruns",
        "recomputed_project_symbol_union", "raw_negative_unchanged",
        "continuation_executor_wall_s", "sum_nonoverlapping_executor_wall_s", "G5")}, indent=2))


if __name__ == "__main__":
    main()
