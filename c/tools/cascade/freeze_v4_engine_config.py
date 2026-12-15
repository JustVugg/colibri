"""Source scope and frozen qualification for one real engine-config accessor."""
import json
from pathlib import Path
import subprocess
import time

from analyze_v4_closure import sha
from preprocess_v4_resident import definition_records
from run_regression import ROOT, OUT

NAME = "coli_v4_engine_config"
HYBRID = sorted(["coli_v4_hybrid_enabled", "coli_v4_hot_split_on",
                 "coli_v4_gpu_resident_first", "g_v4_hyb_cpu_n",
                 "g_v4_hyb_gpu_n", "g_v4_hyb_upload_n"])
INDEXER = "coli_v4_indexer_compressed_values"


def main():
    started = time.monotonic()
    scope_path = OUT / "V4-engine-config-scope.json"
    plan_path = OUT / "V4-engine-config-qualification-plan.json"
    assert not scope_path.exists() and not plan_path.exists(), "No implicit overwrite"
    head_path = OUT / "V4-head-cache-closure-results.json"
    head = json.loads(head_path.read_text())
    assert head["complete"] and head["links"] == head["native_runs"] == 0
    assert set(head["recomputed_original_unresolved_after_object_union"]) == {NAME, INDEXER, *HYBRID}
    head_c = Path(head["private_directory"]) / "c"
    assert sha(head_c / "head-cache.o") == head["object_sha256"]
    assert sha(head_c / "head-cache.d") == head["depfile_sha256"]
    closure_path = OUT / "V4-symbol-closure-analysis.json"
    closure = json.loads(closure_path.read_text())
    source = (head_c / "deepseek_v4.c").read_text(encoding="utf-8")
    assert sha(head_c / "deepseek_v4.c") == head["unchanged_source_sha256"]
    record = definition_records(source, [NAME])[0]
    record["source_line"] = record.pop("preprocessed_line")
    assert record["definition"].splitlines()[1].strip() == "return engine ? &engine->config : NULL;"
    header = (head_c / "deepseek_v4_internal.h").read_text(encoding="utf-8")
    assert "struct ColiV4Engine {\n    ColiDeepSeekV4Config config;" in header
    probe_path = OUT / "V4-resident-preprocess-plan.json"
    probe = json.loads(probe_path.read_text())
    helper_path = OUT / "V4-helper-summary.json"
    helper = json.loads(helper_path.read_text())
    assert len(helper["remaining_original_unresolved_names"]) == 9  # historical, not latest union
    owner_start = source.index("#ifdef COLI_V4_UNIT_RUNTIME")
    owner_end = source.index("#ifdef COLI_V4_UNIT_GPU", owner_start)
    assert owner_start < source.index(record["definition"]) < owner_end
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    scope = {
        "id": "CASCADE-V4-ENGINE-CONFIG-SCOPE-001", "review_commit": current,
        "native_source_commit": head["native_source_commit"],
        "driver_sha256": sha(Path(__file__)), "head_closure_sha256": sha(head_path),
        "original_accessor": record,
        "source_sha256": sha(head_c / "deepseek_v4.c"),
        "internal_header_sha256": sha(head_c / "deepseek_v4_internal.h"),
        "owner": "COLI_V4_UNIT_RUNTIME",
        "layout": {"path": "c/deepseek_v4_internal.h", "struct": "ColiV4Engine",
                   "struct_line": header[:header.index("struct ColiV4Engine {")].count("\n") + 1,
                   "field": "ColiDeepSeekV4Config config", "layout_copy_or_guess_allowed": False},
        "mechanism": "Packaging a real const configuration pointer accessor; no configuration validation, copy, allocation, RNG or backend invocation in its unchanged body",
        "separate_open_groups": {"hybrid_state": HYBRID, "opaque_indexer": [INDEXER]},
        "alternatives": [
            {"choice": "NO_CHANGE", "decision": "Current runtime/default incumbent, no uncertainty reduction"},
            {"choice": "link whole RUNTIME", "decision": "Deferred: engine/store/lifetime dependencies exceed one-pointer scope"},
            {"choice": "unchanged-body shared owner-or-helper region", "decision": "Select for private qualification only"},
            {"choice": "stub, copied engine layout, inline API replacement, production symbol rename, LTO/GC/backend change",
             "decision": "Reject: changes identity/semantics or hides unresolved ownership"}],
        "review_constraints": [
            "Prior layer-helper patch remains integration HOLD; do not compose or apply it",
            "No new tests/test_*.c proposal without a complete normal Make/oracle producer; this fixture stays in private qualification directory",
            "No changes to shared V4_TEST_LINK_OBJS/scratch dependencies in this isolated source-packaging trial",
            "Preprocessed export equality alone is not actual owner-object qualification; include separate baseline/candidate RUNTIME object checks",
            "Never co-link helper and owning RUNTIME in a production link; each packaging mode emits exactly one definition"],
        "native_source_changes": 0, "native_commands": 0,
        "G5": "HOLD", "wall_s": time.monotonic() - started}
    scope_path.write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
    compiler_path = Path(probe["original_provider_command"][0])
    expected_remaining = sorted([*HYBRID, INDEXER])
    plan = {
        "id": "CASCADE-V4-ENGINE-CONFIG-QUALIFICATION-001",
        "status": "FROZEN_NOT_IMPLEMENTED_OR_EXECUTED",
        "procedure": "ADAPTIVE_TRANSFER_DOE; source-packaging/correctness gate, not performance/model transfer",
        "approval": "CASCADE-AUTH-20261129-001",
        "scope_sha256": sha(scope_path), "head_closure_sha256": sha(head_path),
        "original_closure_sha256": sha(closure_path), "prior_helper_summary_sha256": sha(helper_path),
        "provider_plan_sha256": sha(probe_path),
        "hypothesis": "One unchanged accessor may be emitted by an isolated helper without extra project symbols/dependencies, while RUNTIME preserves actual export ownership and callers see identical const pointer/null/non-mutation behavior",
        "implementation": {
            "phase": "New approved-temp private sealed original-source copy only; no repository/native/failed-cache/model/installed/Dory edits",
            "allowed_original_input_change": "c/deepseek_v4.c only",
            "new_helper_unit": "COLI_V4_UNIT_ENGINE_CONFIG_HELPER",
            "source_transform": "Move exactly the frozen complete definition to a shared region outside RUNTIME guarded by defined(COLI_V4_UNIT_RUNTIME) || defined(COLI_V4_UNIT_ENGINE_CONFIG_HELPER), include existing deepseek_v4_internal.h. No expression/signature/string edits or duplicate bodies.",
            "unchanged": ["public/internal headers", "engine layout", "unit metadata", "all Makefiles",
                          "production target/object lists", "selectors", "precision/context/cache/RNG/APIs"],
            "fixture": "Private qualification/engine_config_check.c plus original-body reference source, neither registered as a suite gate nor included in an integration patch",
            "source_oracle": "LF-normalized complete definition exactly equals scoped original, including all literals"},
        "toolchain": {
            "compiler": str(compiler_path), "compiler_sha256": sha(compiler_path),
            "nm": closure["nm"],
            "flags": "Captured child-Make original_provider_command, replacing only per-unit define/source/output/depfile as appropriate; retain GPU_TIER, DUAL_EXPERT_LOADER, LTO=0 and FP flags",
            "environment": "Probe allowlist policy; no CPATH/C_INCLUDE_PATH/GCC_EXEC_PREFIX/LIBRARY_PATH injection",
            "identity": "Verify all original native inputs, compiler/nm, retained18 objects, private layer-helper and HEAD_CACHE artifact seals before reuse"},
        "stages": [
            {"id": "S0-source", "gate": "Only allowed source move; body/header/layout/Make/unit-list identity gates; all other original inputs byte-identical"},
            {"id": "S1-preprocess", "gate": "Three preprocessing commands: original RUNTIME, candidate RUNTIME, candidate helper. Declaration-prefix-aware parser excludes split-line static headers, does not whitelist by name; equal owner external names and original accessor literal-preserving tokens; helper only coli_v4_engine_config"},
            {"id": "S2-owner-objects", "gate": "Compile original and candidate RUNTIME separately under identical flags; nm project definition names/kinds and undefined sets equal, getter strongly defined exactly once each. These control objects must never be co-linked"},
            {"id": "S3-helper-object", "gate": "Compile helper; nm exactly one strong global project definition, zero undefined symbols, no project export collision with retained/layer-helper/head objects. Recompute union: expected seven originals, not actual full-link proof"},
            {"id": "S4-reference", "gate": "Compile frozen original body as independent reference namespace using reference-only macro remapping; no production symbol rename"},
            {"id": "S5-behavior", "gate": "One CPU-only harness links helper+reference, never RUNTIME. Actual header layout, heap-owned fixtures capped64MiB, no engine open/destroy/model/backend. Null returns NULL; real engine returns exactly &engine->config, including distinct objects, repeated calls and configuration mutation visible through same const address. Snapshot complete engine bytes before/after each call to prove non-mutation, compare reference and independent pointer oracle"}
        ],
        "limits": {"compiler_jobs": 1, "preprocess_commands": 3, "preprocess_total_s": 30,
                   "compile_commands": 5, "compile_total_s": 120,
                   "nm_commands": 3, "nm_total_s": 15,
                   "links": 1, "link_timeout_s": 15, "native_helper_runs": 1,
                   "native_helper_timeout_s": 10, "fixture_heap_cap_bytes": 67108864,
                   "total_wall_s": 180, "full_links": 0, "full_regression_retries": 0,
                   "GPU_jobs": 0, "automatic_retries": 0},
        "remaining_groups_if_helper_passes": {"hybrid_state": HYBRID, "opaque_indexer": [INDEXER]},
        "predicted_original_symbol_union_if_helper_passes": expected_remaining,
        "predictions_are_measured_results": False,
        "reuse": "Reuse sealed HEAD_CACHE and layer-helper symbol evidence/artifacts; do not rebuild or rerun their qualification",
        "stop": "Any identity/source/ownership/export/dependency/behavior/process/timeout mismatch stops; preserve negative receipt, no automatic continuation, extra provider, source relaxation or retry",
        "scope_limit": "No Make integration, old failing link, full native regression, head-cache I/O, model/G3/performance or recipient API/tools/cancel/default/rollback credit",
        "rollback": "Original cache and runtime remain NO_CHANGE; retain private evidence, integration requires separate reviewed complete wiring",
        "native_commands_executed_this_freeze": 0, "integrated": False, "G5": "HOLD"}
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scope": scope["id"], "original_definition": record["definition"],
                      "owner": scope["owner"], "real_layout": scope["layout"],
                      "plan": plan["id"], "status": plan["status"],
                      "separate_open_groups": scope["separate_open_groups"],
                      "limits": plan["limits"], "native_commands": 0, "G5": "HOLD"}, indent=2))


if __name__ == "__main__":
    main()
