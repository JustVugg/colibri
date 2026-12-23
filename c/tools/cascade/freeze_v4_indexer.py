"""Inspect real private layouts/aliases and freeze unchanged-unit closure only."""
import hashlib
import json
from pathlib import Path
import re
import time

from analyze_v4_closure import sha, source_units, source_exports, strip_literals, nm_symbols
from preprocess_v4_resident import definition_records
from run_regression import OUT

NAME = "coli_v4_indexer_compressed_values"
INDEXER = "COLI_V4_UNIT_INDEXER"
COMPRESSOR = "COLI_V4_UNIT_COMPRESSOR"


def layout_record(source, unit_body):
    match = re.search(r"(?ms)^struct ColiDeepSeekV4Indexer \{.*?^\};", unit_body)
    assert match, "Actual private layout required"
    text = match.group()
    fields = [line.strip() for line in strip_literals(text).splitlines()[1:-1] if line.strip()]
    return {"definition": text, "definition_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "fields": fields, "field_count": len(fields)}


def command_for(original, unit, output):
    command = list(original)
    assert command.count("-DCOLI_V4_UNIT_LAYER") == 1 and "-c" in command
    command[command.index("-DCOLI_V4_UNIT_LAYER")] = "-D" + unit
    command[command.index("-MF") + 1] = output + ".d"
    command[command.index("-o") + 1] = output
    return command


def main():
    start = time.monotonic()
    scope_path = OUT / "V4-indexer-scope.json"
    plan_path = OUT / "V4-indexer-closure-plan.json"
    assert not scope_path.exists() and not plan_path.exists(), "No overwrite"
    hybrid_path = OUT / "V4-hybrid-state-summary.json"
    hybrid = json.loads(hybrid_path.read_text())
    assert hybrid["remaining_original_symbol_union"] == [NAME]
    closure_path = OUT / "V4-symbol-closure-analysis.json"
    closure = json.loads(closure_path.read_text())
    head_path = OUT / "V4-head-cache-closure-results.json"
    head = json.loads(head_path.read_text())
    c = Path(head["private_directory"]) / "c"
    assert sha(c / "deepseek_v4.c") == head["unchanged_source_sha256"]
    source = (c / "deepseek_v4.c").read_text(encoding="utf-8")
    units = source_units(source)
    live, snapshot = units[INDEXER + ".o"], units["COLI_V4_UNIT_INDEXER_SNAPSHOT.o"]
    live_layout, snapshot_layout = layout_record(source, live), layout_record(source, snapshot)
    assert live_layout["fields"][:snapshot_layout["field_count"]] == snapshot_layout["fields"]
    assert live_layout["field_count"] == 10 and snapshot_layout["field_count"] == 7
    aliases = dict(re.findall(r"(?m)^#define (coli_v4_indexer_\w+) (snapshot_copy_indexer_\w+)\s*$", snapshot))
    assert aliases[NAME] == "snapshot_copy_indexer_values"
    for name in aliases:
        assert "#undef " + name in snapshot
    for unit, record in ((INDEXER, live_layout), ("COLI_V4_UNIT_INDEXER_SNAPSHOT", snapshot_layout)):
        at = source.index(record["definition"], source.index("#ifdef " + unit))
        record["source_line"] = source[:at].count("\n") + 1
    accessor_records = []
    for unit, text in ((INDEXER, live), ("COLI_V4_UNIT_INDEXER_SNAPSHOT", snapshot)):
        record = definition_records(text, [NAME])[0]
        at = source.index(record["definition"], source.index("#ifdef " + unit))
        record.pop("preprocessed_line")
        record.update(unit=unit, source_line=source[:at].count("\n") + 1)
        accessor_records.append(record)
    supplied = set().union(*(set(row["definitions"]) for row in closure["object_rows"]))
    symbols = []
    for filename, key in (("V4-helper-summary.json", "helper_nm"),
                          ("V4-head-cache-closure-results.json", "nm_stdout"),
                          ("V4-engine-config-summary.json", "helper_nm")):
        symbols.append(json.loads((OUT / filename).read_text())[key])
    hybrid_raw_path = OUT / "V4-hybrid-state-qualification-results.json"
    assert sha(hybrid_raw_path) == hybrid["result_sha256"]
    symbols.append(json.loads(hybrid_raw_path.read_text())["cells"]["T1D1"]["nm"])
    for text in symbols:
        supplied.update(nm_symbols(text)[0])
    index_exports = source_exports(live)
    comp_exports = source_exports(units[COMPRESSOR + ".o"])
    calls = set(re.findall(r"\b(coli_\w+)\s*\(", strip_literals(live)))
    pending = calls - supplied - index_exports
    companion_calls = sorted(pending & comp_exports)
    assert len(companion_calls) == 6
    assert not (comp_exports & supplied)
    assert not (index_exports & supplied)
    scope = {
        "id": "CASCADE-V4-INDEXER-SCOPE-001", "native_source_commit": head["native_source_commit"],
        "driver_sha256": sha(Path(__file__)), "hybrid_summary_sha256": sha(hybrid_path),
        "source_sha256": sha(c / "deepseek_v4.c"),
        "actual_live_layout": live_layout, "actual_snapshot_layout": snapshot_layout,
        "same_prefix_does_not_prove_C_type_or_ABI_equivalence": True,
        "layout_size_alignment_or_runtime_failure_measured": False,
        "snapshot_macro_aliases": aliases,
        "alias_scope": "Source #define/#undef evidence only; no new preprocessing. INDEXER_SNAPSHOT maps accessor to snapshot_copy_indexer_values, not missing public name.",
        "accessor_definitions": accessor_records,
        "opaque_public_declaration": "typedef struct ColiDeepSeekV4Indexer ColiDeepSeekV4Indexer;",
        "lexical_indexer_calls_not_already_supplied": sorted(pending),
        "lexical_companion_calls": companion_calls,
        "lexical_inline_or_disabled_calls": sorted(pending - comp_exports),
        "inline_or_branch_evidence": [
            "deepseek_v4_internal.h: static inline coli_v4_ggml_view",
            "native_quant.h: coli_v4_vk_fp8 is static inline under COLI_VULKAN, absent from frozen compile flags"],
        "indexer_source_export_upper_bound": sorted(index_exports),
        "compressor_source_exports": sorted(comp_exports),
        "decision": "Prefer unchanged INDEXER then at most one measured-dependency-admitted unchanged COMPRESSOR object over a new layout/accessor split",
        "alternatives": [
            {"choice": "NO_CHANGE", "decision": "Retains current one-name boundary with no extra evidence"},
            {"choice": "snapshot alias as missing public accessor", "decision": "Reject: renamed symbol, different private layout; no type-punning or name substitution"},
            {"choice": "new shared layout/accessor region", "decision": "Defer: requires layout/alias/owner/behavior proofs; greater cost/risk than unchanged objects"},
            {"choice": "unchanged units", "decision": "Select bounded symbol-closure probe; no layout or native source edit"}],
        "native_source_changes": 0, "native_commands": 0, "G5": "HOLD",
        "wall_s": time.monotonic() - start}
    scope_path.write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
    probe_path = OUT / "V4-resident-preprocess-plan.json"
    probe = json.loads(probe_path.read_text())
    cc = Path(probe["original_provider_command"][0])
    expected_index_exports = sorted(index_exports - {"coli_v4_indexer_reserve"})
    assert "int coli_v4_indexer_reserve" in live and "#ifdef COLI_VULKAN" in live
    plan = {
        "id": "CASCADE-V4-INDEXER-CLOSURE-001", "status": "FROZEN_NOT_EXECUTED",
        "procedure": "ADAPTIVE_TRANSFER_DOE; unchanged-unit object closure, not layout repair/performance",
        "approval": "CASCADE-AUTH-20261129-001", "scope_sha256": sha(scope_path),
        "hybrid_summary_sha256": sha(hybrid_path), "head_closure_sha256": sha(head_path),
        "original_closure_sha256": sha(closure_path), "provider_plan_sha256": sha(probe_path),
        "engine_summary_sha256": sha(OUT / "V4-engine-config-summary.json"),
        "layer_summary_sha256": sha(OUT / "V4-helper-summary.json"),
        "hypothesis": "Original public INDEXER accessor can be supplied by unchanged INDEXER, with at most its one known COMPRESSOR provider, without new project dependencies or collisions",
        "compiler_sha256": sha(cc), "nm": closure["nm"],
        "configuration": "Exact original Windows/LTO=0 child-Make flags, GPU_TIER/DUAL retained, no COLI_VULKAN or COLI_CUDA injection. No model/context/precision/cache/RNG/selector changes.",
        "private_copy": "New approved-temp sealed original-source/header copy, byte-identical. No prototype composition, source/Make/header/layout edit, snapshot compilation or integration.",
        "first_command": command_for(probe["original_provider_command"], INDEXER, "indexer.o"),
        "conditional_companion_command": command_for(probe["original_provider_command"], COMPRESSOR, "compressor.o"),
        "nm_commands": [[str(cc.with_name("nm.exe")), "-g", "-P", "indexer.o"],
                        [str(cc.with_name("nm.exe")), "-g", "-P", "compressor.o"]],
        "admission": [
            "Verify all original inputs/retained objects, compiler/nm and all qualified layer/head/engine/hybrid artifact seals",
            "Copy original native inputs privately and verify bytes; reuse previous artifacts/symbol receipts without rerun"],
        "stages": [
            {"id": "S1-indexer", "gate": "One unchanged INDEXER compile and nm. Strong project definitions exactly predicted current-flag exports, required public accessor once, no retained/helper collision. Record all project/system undefineds."},
            {"id": "S2-dependency", "gate": "Subtract measured indexer definitions and sealed retained/helper definitions from measured required project symbols. If empty, skip companion. If nonempty subset of frozen companion export whitelist, admit exactly COMPRESSOR. Any other name is HOLD; no unplanned provider."},
            {"id": "S3-companion", "gate": "If admitted, one unchanged COMPRESSOR compile/nm. Exact predicted project exports, no collision with retained/helper/INDEXER. Preserve all observed undefineds; no alternate flags or retries."},
            {"id": "S4-union", "gate": "Recompute project undefined-minus-defined union from all sealed retained/qualified helpers plus new object(s). Require empty project remainder and no new project collision; otherwise HOLD. Controls/reference namespaces excluded. No actual link or native run."}],
        "predictions": {
            "indexer_project_exports": expected_index_exports,
            "disabled_vulkan_export": "coli_v4_indexer_reserve",
            "expected_new_indexer_project_dependencies": companion_calls,
            "companion_export_admission_whitelist": sorted(comp_exports),
            "compressor_project_exports": sorted(comp_exports),
            "final_original_project_symbol_union": [],
            "are_measured_results": False},
        "limits": {"compiler_jobs": 1, "compile_commands": 2, "compile_per_command_s": 30,
                   "compile_total_s": 60, "nm_commands": 2, "nm_per_command_s": 5,
                   "total_wall_s": 80, "preprocess_commands": 0, "links": 0,
                   "native_runs": 0, "GPU_jobs": 0, "full_regression_retries": 0,
                   "automatic_retries": 0},
        "stop": "Any drift/compile/symbol/collision/timeout/uncovered dependency failure stops and preserves negatives; no extra provider, accessor shim, layout merge, link or full-regression release.",
        "scope_limit": "Empty project-symbol union, if measured, is not actual link success, library resolution, live/snapshot ABI validation, indexer/compressor numerical/cache correctness, model/G3 or native regression/G5.",
        "integration_blockers_retained": hybrid["remaining_integration_blockers"],
        "native_commands_executed_this_freeze": 0, "integrated": False, "G5": "HOLD"}
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scope": scope["id"], "live_layout_fields": live_layout["field_count"],
        "snapshot_layout_fields": snapshot_layout["field_count"], "snapshot_accessor_alias": aliases[NAME],
        "lexical_companion_calls": companion_calls, "decision": scope["decision"],
        "plan": plan["id"], "status": plan["status"], "limits": plan["limits"],
        "native_commands": 0, "G5": "HOLD"}, indent=2))


if __name__ == "__main__":
    main()
