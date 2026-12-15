"""Read-only helper proposal review and nine-name source partition/next plan."""
import json
from pathlib import Path
import re
import time

from analyze_v4_closure import sha, source_units, source_exports
from preprocess_v4_resident import definition_records
from run_regression import ROOT, OUT


GROUPS = {
    "hybrid_state": ("COLI_V4_UNIT_BLOCK_HYBRID", [
        "coli_v4_hybrid_enabled", "coli_v4_hot_split_on", "coli_v4_gpu_resident_first",
        "g_v4_hyb_cpu_n", "g_v4_hyb_gpu_n", "g_v4_hyb_upload_n"]),
    "head_cache": ("COLI_V4_UNIT_HEAD_CACHE", ["coli_v4_head_cache_load"]),
    "indexer_view": ("COLI_V4_UNIT_INDEXER", ["coli_v4_indexer_compressed_values"]),
    "engine_view": ("COLI_V4_UNIT_RUNTIME", ["coli_v4_engine_config"])
}


def main():
    started = time.monotonic()
    output = OUT / "V4-remaining-partition.json"
    plan_path = OUT / "V4-head-cache-closure-plan.json"
    assert not output.exists() and not plan_path.exists(), "Preserve evidence"
    summary_path = OUT / "V4-helper-summary.json"
    summary = json.loads(summary_path.read_text())
    closure_path = OUT / "V4-symbol-closure-analysis.json"
    closure = json.loads(closure_path.read_text())
    patch_path = OUT / "V4-helper-private-candidate.patch"
    assert sha(patch_path) == summary["private_candidate_patch_sha256"]
    continuation = json.loads((OUT / "V4-helper-continuation-results.json").read_text())
    private_c = Path(continuation["private_directory"]) / "c"
    private_plan = json.loads((OUT / "V4-helper-continuation-plan.json").read_text())
    for name, digest in private_plan["private_input_seals"].items():
        assert sha(private_c / name) == digest, "Private candidate drift: " + name
    original = json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())
    cache = Path(original["private_directory"]) / "c"
    for row in closure["object_rows"]:
        assert sha(cache / row["path"]) == row["sha256"]
    source = (cache / "deepseek_v4.c").read_text(encoding="utf-8")
    assert sha(cache / "deepseek_v4.c") == closure["native_input_seals"]["deepseek_v4.c"]
    units = source_units(source)
    partition = []
    for group, (unit, names) in GROUPS.items():
        body = units[unit + ".o"]
        records = definition_records(body, [n for n in names if n.startswith("coli_")])
        for record in records:
            pos = source.index(record["definition"], source.index("#ifdef " + unit))
            record["source_line"] = source.count("\n", 0, pos) + 1
            record.pop("preprocessed_line")
        data = [line for line in body.splitlines() if
                line.startswith("unsigned long long g_v4_hyb_")]
        partition.append({"group": group, "unit": unit, "original_missing_names": names,
                          "functions": records, "storage_declarations": data})
    names = [name for row in partition for name in row["original_missing_names"]]
    assert len(names) == len(set(names)) == 9
    assert set(names) == set(summary["remaining_original_unresolved_names"])
    parent = (private_c / "Makefile").read_text()
    scratch = parent.split("dsv4-route-scratch-test:", 1)[1].split("\nendif", 1)[0]
    assert "$(filter-out COLI_V4_UNIT_GPU.o,$(V4_TEST_LINK_OBJS))" in scratch
    assert "$(V4_LAYER_GPU_TEST_OBJ)" not in scratch
    assert not re.search(r"(?m)^tests/test_v4_layer_gpu_helpers\$\(EXE\):", parent)
    assert "reference_layer_gpu(" in (private_c / "tests/test_v4_layer_gpu_helpers.c").read_text()
    head_body = units["COLI_V4_UNIT_HEAD_CACHE.o"]
    exports = sorted(source_exports(head_body))
    calls = ["coli_st_find", "coli_st_tensor_shard", "coli_st_read_at"]
    providers = {symbol: [row["path"] for row in closure["object_rows"] if symbol in row["definitions"]]
                 for symbol in calls}
    assert all(value == ["COLI_V4_UNIT_ST.o"] for value in providers.values())
    retained = set().union(*(set(row["definitions"]) for row in closure["object_rows"]))
    helper_defined = {"coli_v4_layer_gpu", "coli_v4_layer_gpu_set"}
    assert not (set(exports) & (retained | helper_defined))
    report = {
        "id": "CASCADE-V4-REVIEW-PARTITION-001",
        "source_commit": original["source_commit"],
        "driver_sha256": sha(Path(__file__)),
        "helper_summary_sha256": sha(summary_path), "original_closure_sha256": sha(closure_path),
        "helper_patch_sha256": sha(patch_path),
        "review_disposition": "PRIVATE_HELPER_PROOF_RETAINED; INTEGRATION_HOLD",
        "review_findings": [
            {"id": "V4-REVIEW-001", "severity": "integration_blocker",
             "finding": "New fixture calls reference-only symbols but proposal supplies neither reference producer nor explicit Make gate. Rule-derived inventory does not auto-register arbitrary .c files; do not infer a new suite failure just from its presence.",
             "evidence": "c/Makefile:538-551 and private candidate fixture/absence of tests/test_v4_layer_gpu_helpers$(EXE):",
             "required": "Keep fixture private or provide reviewed standalone oracle build and explicit gated rule before integration."},
            {"id": "V4-REVIEW-002", "severity": "integration_blocker",
             "finding": "Shared V4_TEST_LINK_OBJS now includes helper, but dsv4-route-scratch-test's submake request does not build helper. First-use target may lack its object; source finding only, no CUDA/scratch link run.",
             "evidence": scratch.strip(),
             "required": "Cover all consumers of changed link list with explicit helper build/prerequisites and fake-compiler first-use test; no GPU execution needed."},
            {"id": "V4-REVIEW-003", "severity": "qualification_boundary",
             "finding": "Moving internal-header inclusion before resident reference aliases changes declaration ordering; resident preprocessed exports/accessor tokens match, but full resident object/engine was not compiled.",
             "required": "Retain scope boundary; separately gate resident compile/declaration correctness before repository integration."}],
        "partition": partition,
        "group_risks": {
            "hybrid_state": "Six names under GPU_TIER: getenv/atoi cached selectors plus shared mutable counters. hot_split also depends on g_v4_hot_split_auto/real setter; keep process caching, defaults, DUAL_EXPERT_LOADER branch and single storage ownership. Never duplicate static state or stub flags.",
            "head_cache": "Real allocation/read/error/cache replacement behavior. Whole existing unchanged unit has no predicted retained-symbol collision; all three direct ST calls have sealed providers. Symbol closure would not test I/O/lifecycle behavior.",
            "indexer_view": "compressed accessor uses private Indexer layout in INDEXER (with separate macro-renamed snapshot copy); do not guess or expose layout solely to force link.",
            "engine_view": "One null-safe engine->config pointer accessor, engine layout is in internal header. Whole RUNTIME drags engine/store lifetime; extract only under a separately qualified ownership-preserving split."},
        "ranked_options": [
            {"rank": 1, "choice": "Unchanged HEAD_CACHE object-only closure",
             "rationale": "No source repair; one compile/nm can test predicted full provider coverage from retained ST, removes one original name if true. Lowest immediate dependency uncertainty/cost."},
            {"rank": 2, "choice": "engine-config accessor packaging",
             "rationale": "Tiny body but new source edit/ownership/behavior proof needed; defer behind unchanged-unit discriminator."},
            {"rank": 3, "choice": "hybrid selector/counter shared unit",
             "rationale": "Six names but static initialization/shared state and feature branches make a naive copied shim unsafe; separate process/branch tests needed."},
            {"rank": 4, "choice": "private indexer accessor layout",
             "rationale": "Opaque type and snapshot aliases require deliberate internal ownership design; no type punning."}],
        "head_cache_prediction": {"exports": exports, "project_dependencies": calls,
                                  "sealed_providers": providers,
                                  "predicted_export_collisions": [],
                                  "is_measured_object_closure": False},
        "native_commands": 0, "GPU_jobs": 0, "integrated": False, "G5": "HOLD",
        "wall_s": time.monotonic() - started}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    probe_path = OUT / "V4-resident-preprocess-plan.json"
    probe = json.loads(probe_path.read_text())
    command = list(probe["original_provider_command"])
    command[command.index("-DCOLI_V4_UNIT_LAYER")] = "-DCOLI_V4_UNIT_HEAD_CACHE"
    command[command.index("-MF") + 1] = "head-cache.d"
    command[command.index("-o") + 1] = "head-cache.o"
    expected_remaining = sorted(set(names) - {"coli_v4_head_cache_load"})
    plan = {
        "id": "CASCADE-V4-HEAD-CLOSURE-001", "status": "FROZEN_NOT_EXECUTED",
        "approval": "CASCADE-AUTH-20261129-001", "review_partition_sha256": sha(output),
        "original_closure_sha256": sha(closure_path), "provider_plan_sha256": sha(probe_path),
        "helper_summary_sha256": sha(summary_path),
        "hypothesis": "Existing unchanged HEAD_CACHE unit's project undefineds are exactly covered by sealed ST; no duplicate project exports or new transitive project dependency",
        "configuration": "Original Windows/LTO=0 child-Make flags, including GPU_TIER and DUAL_EXPERT_LOADER. No code/selector/context/model changes; build scope only.",
        "private_copy": "New approved-temp copy of original sealed native inputs; no candidate integration or cache writes",
        "compiler_sha256": json.loads((OUT / "V4-helper-qualification-plan.json").read_text())["toolchain"]["compiler_sha256"],
        "command": command, "nm_command": [str(Path(command[0]).with_name("nm.exe")), "-g", "-P", "head-cache.o"],
        "admission": ["Verify all original native input, compiler/nm, retained object and helper artifact seals",
                      "Copy unchanged source/headers privately; compare source bytes before compile",
                      "One compile then one nm inspection; preserve exits/timeouts/owned-job state; any unexpected result stops, no retries"],
        "oracles": {
            "strong_project_definitions_exact": exports,
            "project_undefined_exact": sorted(calls),
            "project_undefined_covered_by_retained": providers,
            "no_project_export_collision_with_retained_or_private_helper": True,
            "recomputed_original_unresolved_after_object_union_expected": expected_remaining,
            "do_not_claim": "No actual link performed; eight remaining names are a predicted/recomputed symbol-union boundary, not a successful full link or native regression."},
        "limits": {"compiler_jobs": 1, "compile_commands": 1, "compile_timeout_s": 30,
                   "nm_commands": 1, "nm_timeout_s": 5, "total_wall_s": 45,
                   "preprocess_commands": 0, "links": 0, "native_runs": 0,
                   "GPU_jobs": 0, "full_regression_retries": 0, "automatic_retries": 0},
        "stop": "On unexpected undefined/duplicate/missing symbol or any process/identity failure, HOLD. No source repair, extra provider, link, native I/O test or whole regression follows automatically.",
        "scope": "One unchanged unit's object-symbol closure only. Helper patch remains integration HOLD; original G3/G5/Python/recipient gaps remain.",
        "G5": "HOLD"}
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"review_disposition": report["review_disposition"],
        "integration_blockers": [r["id"] for r in report["review_findings"] if r["severity"] == "integration_blocker"],
        "partition": {r["group"]: len(r["original_missing_names"]) for r in partition},
        "head_cache_prediction": report["head_cache_prediction"], "plan": plan["id"],
        "status": plan["status"], "limits": plan["limits"], "native_commands": 0, "G5": "HOLD"}, indent=2))


if __name__ == "__main__":
    main()
