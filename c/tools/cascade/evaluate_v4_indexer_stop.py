"""Read-only interpretation of the stopped indexer export-prediction gate."""
import json
from pathlib import Path

from analyze_v4_closure import sha, nm_symbols
from run_regression import ROOT, OUT
from run_v4_head_closure import project


def main():
    target = OUT / "V4-indexer-closure-evaluation.json"
    assert not target.exists(), "No overwrite"
    raw_path = OUT / "V4-indexer-closure-results.json"
    raw = json.loads(raw_path.read_text())
    plan_path = OUT / "V4-indexer-closure-plan.json"
    plan = json.loads(plan_path.read_text())
    assert raw["plan_sha256"] == sha(plan_path)
    assert not raw["complete"] and raw["error"]["message"] == "Unexpected project exports: indexer"
    assert raw["compile_commands"] == raw["nm_commands"] == 1
    assert len(raw["steps"]) == 2
    assert all(s["exit_code"] == 0 and not s["timed_out"] and s["owned_job_closed"] for s in raw["steps"])
    candidate = raw["objects"]["indexer"]
    expected = set(plan["predictions"]["indexer_project_exports"])
    actual, required = nm_symbols(candidate["nm"])
    actual = project(actual)
    assert expected - actual == {"coli_v4_indexer_set_count"} and not (actual - expected)
    private = Path(raw["private_directory"])
    c = private / "c"
    assert sha(c / "indexer.o") == candidate["object_sha256"]
    assert sha(c / "indexer.o.d") == candidate["depfile_sha256"]
    assert not (c / "compressor.o").exists()
    source = (c / "deepseek_v4.c").read_text(encoding="utf-8")
    start = source.index("#ifdef COLI_VULKAN\nint coli_v4_indexer_reserve(")
    end = source.index("\n#endif", start)
    guard = source[start:end + len("\n#endif")]
    assert "int coli_v4_indexer_set_count(" in guard
    closure = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
    inputs = {**closure["native_input_seals"], **closure["source_seals"]}
    assert all(sha(c / name) == digest for name, digest in inputs.items())
    cache = Path(json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())["private_directory"]) / "c"
    assert all(sha(cache / r["path"]) == r["sha256"] for r in closure["object_rows"])
    defined = set().union(*(set(row["definitions"]) for row in closure["object_rows"]))
    pending = set().union(*(set(row["undefined"]) for row in closure["object_rows"]))
    files = [("V4-helper-summary.json", "helper_nm"), ("V4-head-cache-closure-results.json", "nm_stdout"),
             ("V4-engine-config-summary.json", "helper_nm")]
    texts = [json.loads((OUT / name).read_text())[key] for name, key in files]
    hybrid = json.loads((OUT / "V4-hybrid-state-qualification-results.json").read_text())
    texts.append(hybrid["cells"]["T1D1"]["nm"])
    for text in texts:
        d, u = nm_symbols(text)
        defined.update(d)
        pending.update(u)
    prior = sorted(project(pending - defined))
    assert prior == ["coli_v4_indexer_compressed_values"]
    collisions = sorted(actual & project(defined))
    assert not collisions
    missing = sorted(project(required - (defined | actual)))
    assert missing == plan["predictions"]["expected_new_indexer_project_dependencies"]
    assert set(missing) <= set(plan["predictions"]["companion_export_admission_whitelist"])
    d, u = nm_symbols(candidate["nm"])
    candidate_union = sorted(project((pending | u) - (defined | d)))
    assert candidate_union == missing
    report = {
        "id": "CASCADE-V4-INDEXER-STOP-EVALUATION-001",
        "raw_negative_sha256": sha(raw_path), "plan_sha256": sha(plan_path),
        "driver_sha256": sha(Path(__file__)), "read_only_evaluation_complete": True,
        "native_source_commit": raw["native_source_commit"],
        "native_compile_and_nm_successful": True, "frozen_export_gate": "HOLD_RETAINED",
        "expected_project_export_count": len(expected), "actual_project_export_count": len(actual),
        "missing_predicted_export": sorted(expected - actual),
        "unexpected_actual_export": sorted(actual - expected),
        "source_guard_line": source[:start].count("\n") + 1,
        "source_guard_definition": guard,
        "diagnosis": "Frozen source prediction excluded reserve but overlooked set_count in the same Vulkan-only block. Original flags define no COLI_VULKAN, so both exports are absent. No source repair or backend change indicated by this result.",
        "public_accessor_present": "coli_v4_indexer_compressed_values" in actual,
        "project_export_collisions": collisions,
        "measured_new_indexer_project_dependencies": missing,
        "dependencies_fit_frozen_whitelist_read_only": True,
        "companion_admitted": False, "companion_compiled": False,
        "admission_boundary": "Raw S1 failed before S2; evaluating saved names does not grant COMPRESSOR admission or waive the export mismatch.",
        "prior_qualified_project_union_retained": prior,
        "candidate_partial_project_union_not_qualified": candidate_union,
        "object_sha256": candidate["object_sha256"], "depfile_sha256": candidate["depfile_sha256"],
        "all_copied_inputs_unchanged": True, "original_objects_unchanged": True,
        "new_compile_commands": 0, "new_nm_commands": 0, "links": 0, "native_runs": 0,
        "GPU_jobs": 0, "full_regression_retries": 0, "integrated": False,
        "old_negative_waived": False,
        "next": "Review full relevant guard span and freeze a distinct no-INDEXER-rebuild continuation only after corrected export oracle/identity gates; no automatic continuation now.",
        "G5": "HOLD"}
    assert (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8") == source
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("id", "frozen_export_gate", "expected_project_export_count",
        "actual_project_export_count", "missing_predicted_export", "public_accessor_present",
        "measured_new_indexer_project_dependencies", "companion_admitted", "companion_compiled",
        "new_compile_commands", "new_nm_commands", "old_negative_waived", "G5")}, indent=2))


if __name__ == "__main__":
    main()
