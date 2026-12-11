"""Read-only evaluation of saved preprocessing after a strict expectation HOLD."""
import json
from pathlib import Path
import re

from analyze_v4_closure import sha, source_exports
from preprocess_v4_resident import definition_records
from run_regression import OUT


def main():
    target = OUT / "V4-resident-preprocess-evaluation.json"
    assert not target.exists(), "Preserve evaluation"
    freeze_path = OUT / "V4-resident-preprocess-plan.json"
    freeze = json.loads(freeze_path.read_text())
    receipt_path = OUT / "V4-resident-preprocess-results.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["plan_sha256"] == sha(freeze_path)
    assert not receipt["complete"] and receipt["error"]["type"] == "AssertionError"
    assert len(receipt["steps"]) == 1
    step = receipt["steps"][0]
    assert step["exit_code"] == 0 and not step["timed_out"] and step["owned_job_closed"]
    private = Path(freeze["private_directory"])
    pp_path = private / "c/resident.i"
    pp = pp_path.read_text(encoding="utf-8")
    analysis = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
    assert freeze["analysis_sha256"] == sha(OUT / "V4-symbol-closure-analysis.json")
    layer = next(r for r in analysis["object_rows"] if r["path"] == "COLI_V4_UNIT_LAYER.o")
    exports = source_exports(pp)
    duplicates = sorted(exports & set(layer["definitions"]))
    assert duplicates == sorted(freeze["expected_duplicates"] + ["coli_v4_layer_load", "coli_v4_layer_free"])
    definitions = definition_records(pp, duplicates)
    inputs = {}
    for name in sorted(set(re.findall(r'^# \d+ "([^"]+)"', pp, re.M)) -
                       {"<built-in>", "<command-line>"}):
        path = Path(name)
        if not path.is_absolute():
            path = private / "c" / path
        assert path.is_file(), name
        inputs[name] = sha(path)
    original = json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())
    cache = Path(original["private_directory"]) / "c"
    unchanged = all(sha(cache / row["path"]) == row["sha256"] for row in analysis["object_rows"])
    assert unchanged
    assert sha(OUT.parents[2] / "c/tools/cascade/preprocess_v4_resident.py") == freeze["driver_sha256"]
    report = {
        "id": "CASCADE-V4-RESIDENT-EVALUATION-001", "raw_receipt_sha256": sha(receipt_path),
        "frozen_probe_sha256": sha(freeze_path), "complete": True,
        "preprocessing_exit_code": step["exit_code"], "preprocessing_timed_out": step["timed_out"],
        "driver_expected_set_check": "HOLD: original three-name prediction was incomplete; retain complete=false/error receipt",
        "preprocessed_sha256": sha(pp_path), "depfile_sha256": sha(private / "c/resident.d"),
        "output_seal_scope": "Saved output sealed during read-only post-failure evaluation, not by the original driver before its assertion. No compiler/preprocessor rerun.",
        "linemarker_input_sha256": inputs,
        "duplicate_definitions": definitions,
        "additional_duplicates_beyond_prediction": ["coli_v4_layer_free", "coli_v4_layer_load"],
        "prediction_revision": "Raw source alias filtering suppresses load/free across the whole unit, but #undef restores the public names for resident wrappers. Preprocessed definition evidence supersedes that partial lexical prediction.",
        "gpu_helper_definitions": definition_records(pp, ["coli_v4_layer_gpu", "coli_v4_layer_gpu_set"]),
        "retained_objects_unchanged": unchanged,
        "private_objects_produced": [str(p.relative_to(private)) for p in private.rglob("*.o")],
        "new_preprocessing_commands": 0, "new_compilations": 0, "new_links": 0,
        "native_executions": 0, "GPU_jobs": 0, "matched_link_arms_executed": 0,
        "decision": "REJECT_BLIND_RESIDENT_ADDITION; stop frozen additive plan before compilation",
        "minimal_repair_scope": {
            "status": "SOURCE_DESIGN_ONLY_NOT_IMPLEMENTED_OR_RELEASED",
            "choice": "Shared real layer-GPU accessor unit, not entire resident provider or fake stubs",
            "new_test_unit": "COLI_V4_UNIT_LAYER_GPU_HELPERS",
            "exports": ["coli_v4_layer_gpu", "coli_v4_layer_gpu_set"],
            "source": "Move the two existing accessor bodies unchanged into a shared region guarded by LAYER_RESIDENT OR LAYER_GPU_HELPERS; resident object retains existing ownership, test-only helper object exports only these two. Do not compile the whole resident unit for tests.",
            "wiring": "Add helper object to test prerequisites/link list only; retain production target list/resident ownership; use existing per-unit flags and dependency generation. Generator not found in current c tree: determine authoritative edit/generation route before implementation.",
            "qualification": ["Verbatim-body and public-signature equality against original source",
                              "Exact helper nm exports: only two accessors, no five conflicting layer names",
                              "Actual helper null/missing/weight/bare-name lookup and set/get tests, unchanged semantics",
                              "Retained resident preprocessing confirms unchanged existing export ownership",
                              "Track remaining nine original unresolved names separately; do not claim full closure"],
            "remaining_original_unresolved_names": sorted(set(analysis["object_project_symbols_unresolved"]) -
                                                         {"coli_v4_layer_gpu", "coli_v4_layer_gpu_set"}),
            "forbidden": ["stubs", "LTO/GC switch", "backend disabling", "original-cache writes",
                          "full regression retry", "model/server start", "promotion"]},
        "old_negative_receipt_waived": False, "G5": "HOLD"}
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("id", "complete", "preprocessing_exit_code", "driver_expected_set_check",
                       "additional_duplicates_beyond_prediction", "decision", "retained_objects_unchanged",
                       "private_objects_produced", "new_preprocessing_commands", "new_compilations",
                       "new_links", "G5")} |
                     {"duplicate_names": [r["symbol"] for r in definitions]}, indent=2))


if __name__ == "__main__":
    main()
