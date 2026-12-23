"""Scope real shared hybrid selector/storage ownership; freeze, never execute."""
import json
from pathlib import Path
import time

from analyze_v4_closure import LIVE, sha
from freeze_v4_engine_config import HYBRID, INDEXER
from preprocess_v4_resident import definition_records
from run_regression import OUT

FUNCTIONS = ["coli_v4_hybrid_enabled", "coli_v4_hot_split_auto",
             "coli_v4_hot_split_on", "coli_v4_gpu_resident_first"]
STORAGE = ["g_v4_hyb_fill_bw", "g_v4_hyb_host_bw", "g_v4_hyb_gpu_n",
           "g_v4_hyb_cpu_n", "g_v4_hyb_upload_n", "g_v4_hyb_skip_n"]
DECLARATIONS = [
    "static int g_v4_hot_split_auto;",
    "double g_v4_hyb_fill_bw;   /* experts/s uploaded, EMA */",
    "double g_v4_hyb_host_bw;   /* experts/s host-computed, EMA */",
    "unsigned long long g_v4_hyb_gpu_n, g_v4_hyb_cpu_n;",
    "unsigned long long g_v4_hyb_upload_n, g_v4_hyb_skip_n;"]


def profiles():
    rows = [(None, None, None), ("", "", ""), ("0", "0", "0"), ("1", "1", "1"),
            ("-1", "-1", "-1"), ("2", "2", "2"), ("junk", "junk", "junk"),
            ("  +1tail", "  +1tail", "  +1tail"),
            ("1", "0", "0"), ("0", "1", "0"), ("0", "0", "1"), ("0", "   ", "0")]
    hybrid = [0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0]
    hot = [None, None, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0]
    resident = [0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0]
    return [{"id": f"P{i:02d}", "initial_env": dict(zip(
                 ["DSV4_HYBRID", "V4_HOT_SPLIT", "V4_GPU_RESIDENT_FIRST"], row)),
             "auto_before_first_call": (0, 7, -3)[i % 3],
             "independent_expected": {"hybrid": hybrid[i], "hot_uses_auto": hot[i] is None,
                                      "hot_explicit": hot[i], "resident_dual0": 0,
                                      "resident_dual1": resident[i]}}
            for i, row in enumerate(rows)]


def main():
    start = time.monotonic()
    scope_path = OUT / "V4-hybrid-state-scope.json"
    plan_path = OUT / "V4-hybrid-state-qualification-plan.json"
    assert not scope_path.exists() and not plan_path.exists(), "No overwrite"
    engine_path = OUT / "V4-engine-config-summary.json"
    engine = json.loads(engine_path.read_text())
    assert engine["remaining_original_symbol_union"] == sorted([*HYBRID, INDEXER])
    head_path = OUT / "V4-head-cache-closure-results.json"
    head = json.loads(head_path.read_text())
    c = Path(head["private_directory"]) / "c"
    assert sha(c / "deepseek_v4.c") == head["unchanged_source_sha256"]
    source = (c / "deepseek_v4.c").read_text(encoding="utf-8")
    records = definition_records(source, FUNCTIONS)
    for record in records:
        record["source_line"] = record.pop("preprocessed_line")
    declarations = []
    for declaration in DECLARATIONS:
        assert source.count(declaration) == 1
        declarations.append({"declaration": declaration,
            "source_line": source[:source.index(declaration)].count("\n") + 1})
    # Freeze actual integer conversion/caching, not a convenient boolean surrogate.
    bodies = {row["symbol"]: row["definition"] for row in records}
    assert 'setting && atoi(setting) != 0' in bodies["coli_v4_hybrid_enabled"]
    assert 'text && *text ? atoi(text) != 0 : -1' in bodies["coli_v4_hot_split_on"]
    assert "setting >= 0 ? setting : g_v4_hot_split_auto" in bodies["coli_v4_hot_split_on"]
    assert "#ifdef COLI_V4_EXPERIMENTAL_DUAL_EXPERT_LOADER" in bodies["coli_v4_gpu_resident_first"]
    source_unit_start = source.index("#ifdef COLI_V4_UNIT_BLOCK_HYBRID")
    source_unit_end = source.index("#ifdef COLI_V4_UNIT_COMPRESSOR_SNAPSHOT", source_unit_start)
    assert all(source_unit_start < source.index(r["definition"]) < source_unit_end for r in records)
    donor = {name: sha(LIVE / name) for name in
             ("DORY_OPTIMISATION.pdl.json", "SEQUENTIAL_DOE.md", "CAUSAL_MODEL.md",
              "OPTIMIZATION_LEDGER.md", "COORDINATION.md", "ROADMAP.md", "LANDSCAPE.md",
              "TRANSFER_REGISTRY.json", "CALR_ROUTE.md", "WORKLOAD_MANIFEST.json")}
    scope = {
        "id": "CASCADE-V4-HYBRID-STATE-SCOPE-001", "native_source_commit": head["native_source_commit"],
        "driver_sha256": sha(Path(__file__)), "engine_summary_sha256": sha(engine_path),
        "source_sha256": sha(c / "deepseek_v4.c"),
        "internal_header_sha256": sha(c / "deepseek_v4_internal.h"),
        "owner": "COLI_V4_UNIT_BLOCK_HYBRID", "six_original_unresolved_names": HYBRID,
        "required_complete_helper_functions": FUNCTIONS, "required_external_storage": STORAGE,
        "private_storage": "g_v4_hot_split_auto plus original function-local caches",
        "function_definitions": records, "storage_declarations": declarations,
        "ownership_contract": "One actual definition for each of six external data objects and four public functions per selected owner/helper link. Setter/getter share one private auto value. Preserve function-local cache initializers; no per-observer statics/copies or reset seam.",
        "cache_semantics": {
            "DSV4_HYBRID": "Once per process, missing/empty/non-numeric/0 =>0; atoi nonzero incl negative/prefix forms =>1; later env changes ignored",
            "V4_HOT_SPLIT": "Once per process, missing/empty selects auto forever; nonempty text caches atoi!=0 incl whitespace/nonnumeric=>0. Auto setter still changes returned raw int when auto selected; explicit selection ignores auto.",
            "V4_GPU_RESIDENT_FIRST": "With GPU_TIER+DUAL, once-per-process atoi!=0; without DUAL real original branch returns0 for every env. Without GPU_TIER these functions/storage are not emitted."},
        "exclude": ["V4HotGroup", "v4_hot_group_run", "dsv4_cuda_expert_group",
                    "all unrelated decode counters/EMAs", "opaque indexer layout/accessor"],
        "opaque_indexer_separate": INDEXER,
        "live_donor_document_sha256": donor,
        "native_commands": 0, "native_source_changes": 0, "G5": "HOLD",
        "wall_s": time.monotonic() - start}
    scope_path.write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
    probe_path = OUT / "V4-resident-preprocess-plan.json"
    engine_plan = json.loads((OUT / "V4-engine-config-qualification-plan.json").read_text())
    matrix = [{"id": f"T{tier}D{dual}", "GPU_TIER": tier, "DUAL_EXPERT_LOADER": dual,
               "coded_row": [1, 2*tier-1, 2*dual-1, (2*tier-1)*(2*dual-1)],
               "helper_project_exports": sorted(FUNCTIONS + STORAGE) if tier else [],
               "native_profile_runs": 12 if tier else 0}
              for tier in (0, 1) for dual in (0, 1)]
    plan = {
        "id": "CASCADE-V4-HYBRID-STATE-QUALIFICATION-001",
        "status": "FROZEN_NOT_IMPLEMENTED_OR_EXECUTED", "scope_sha256": sha(scope_path),
        "engine_summary_sha256": sha(engine_path), "head_closure_sha256": sha(head_path),
        "original_closure_sha256": sha(OUT / "V4-symbol-closure-analysis.json"),
        "layer_summary_sha256": sha(OUT / "V4-helper-summary.json"),
        "provider_plan_sha256": sha(probe_path),
        "procedure": "ADAPTIVE_TRANSFER_DOE; source/storage/behavior qualification, not performance screening",
        "approval": "CASCADE-AUTH-20261129-001",
        "hypothesis": "Shared unchanged selector bodies and real zero-initialized storage can be isolated without GPU computation, duplicate state, changed cache/auto semantics or production owner drift",
        "alternatives": [
            {"choice": "NO_CHANGE", "decision": "Runtime/default incumbent; no new closure evidence"},
            {"choice": "real shared ownership group", "decision": "Selected for private qualification only"},
            {"choice": "move only six missing names", "decision": "Reject: loses auto setter/private state and companion storage ownership"},
            {"choice": "copy static caches, stub flags/counters, parse as exact1 or change defaults", "decision": "Reject: breaks original atoi/cache/raw-auto semantics"},
            {"choice": "whole BLOCK_HYBRID/full link retry", "decision": "Reject: unrelated engine/kernel dependencies exceed bounded closure scope"}],
        "implementation": {
            "phase": "New private sealed original-source copy; only deepseek_v4.c may change among original inputs. No integration or prior patch composition.",
            "helper_unit": "COLI_V4_UNIT_HYBRID_STATE_HELPER",
            "shared_guard": "(defined(COLI_V4_UNIT_BLOCK_HYBRID) || defined(COLI_V4_UNIT_HYBRID_STATE_HELPER)) && defined(COLI_V4_GPU_TIER)",
            "move": "Exactly four verbatim function definitions and all five frozen declaration lines (private auto plus six external data objects); preserve local static initializers and inner DUAL guard. Remove originals once, owner continues emitting exactly once.",
            "do_not_move": scope["exclude"],
            "unchanged": ["all headers/layouts", "Makefiles", "generated unit metadata",
                          "production target lists", "public APIs", "model/precision/cache/RNG"],
            "fixtures": "Private qualification directory only, not rule-derived suite inventory. Separate observer TU references actual extern storage; original-body/declaration reference uses reference-only namespace for all public funcs/data.",
            "reference_boundary": "Reference namespace is test-only independent oracle state, never a second production owner. No production function/data rename or storage reset hooks."},
        "toolchain": {"compiler": engine_plan["toolchain"]["compiler"],
                      "compiler_sha256": engine_plan["toolchain"]["compiler_sha256"],
                      "nm": engine_plan["toolchain"]["nm"],
                      "flags": "Captured child-Make flags; four explicit GPU_TIER/DUAL cells replace those two defines only, all FP/LTO/architecture flags fixed. Production owner controls use original T1D1 flags.",
                      "environment": "Reuse allowlist policy. Explicitly set/remove three selector vars per frozen profile before process start; no inherited contamination or CPATH/LIBRARY_PATH injection."},
        "build_branch_matrix": matrix,
        "matrix_scope": "Full-rank 2x2 branch/visibility proof, no fitted throughput interaction or pooled replicates. Tier-off cells have no exported helper and no selector executable; no invented inactive-path measurements.",
        "fresh_process_profiles": profiles(),
        "within_process_actions": [
            "Before first calls assert all six candidate/reference external objects zero; set auto to row's signed value through real setter",
            "Compare cold selectors to original-body reference AND explicit independent atoi/cache/branch oracle",
            "Change each env to opposite numeric decision after first call; cached hybrid/resident-first/explicit-hot decisions must not change",
            "Call actual auto setter with [0,1,-3,7,0]; unset/empty initial hot follows raw auto int despite later env text, explicit hot remains cached",
            "Separate observer TU returns addresses and updates all six real objects; compare with main extern addresses, assert candidate and reference namespaces distinct",
            "Write/read/update gpu/cpu/upload/skip values and both exact binary-fraction EMAs across TUs; prove alias coherence and non-target preservation, no lost duplicate storage",
            "Repeat getters within the same process as semantic checks only, not independent replicates; no cache-reset seam or environment-based rerun"],
        "storage_vectors": {"unsigned_counters": ["0ULL", "1ULL", "17ULL", "ULLONG_MAX"],
                            "counter_wrap": "Defined unsigned ULLONG_MAX+1 wraps to0 across TU writes",
                            "double_EMAs": ["0.0", "0.5", "1.25", "32.0"],
                            "getter_side_effects": "Selector calls must not mutate any of the six external objects",
                            "oracle": "Use frozen per-profile expected constants plus original reference; do not derive expected decisions by calling the candidate or copying its parser"},
        "stages": [
            {"id": "S0-source", "gate": "Allowed exact move, unchanged declarations/bodies/local caches/guards/headers/Make/production list; otherwise HOLD"},
            {"id": "S1-preprocess", "gate": "Original/candidate T1D1 owner external functions/storage and literal-preserving moved bodies equal. Helper full-rank cells emit ten project symbols with tier on, none with tier off; exclude split-line static headers by declaration prefix, not whitelist."},
            {"id": "S2-owner", "gate": "Actual original/candidate BLOCK_HYBRID T1D1 objects: project definition names/kinds and all undefined sets equal; each function/storage owner once. Never co-link control objects."},
            {"id": "S3-helper", "gate": "Compile/nm all four helper cells. Tier-on four strong function+six zero-initialized data symbols, private auto/cache not globally exported, no project/backend undefineds; tier-off no globals/undefineds. Preserve actual CRT getenv/integer-conversion dependencies, compare reference nonproject dependency sets."},
            {"id": "S4-reference-fixture", "gate": "Build original bodies/declarations for T1D0/T1D1 references; one common harness and separate observer TU. Two helper+reference+fixture links only, no owner/backend object. Preserve types and actual storage, no copied observer definitions."},
            {"id": "S5-fresh-process", "gate": "Exactly twelve frozen rows per tier-on binary, twenty-four fresh CPU processes total. All cold/cache/auto/shared-storage/reference/independent oracle checks must pass. Any failed row stops; never retry it."},
            {"id": "S6-union", "gate": "Reuse sealed retained/layer/head/engine-config symbols and T1D1 helper only. No collisions/new project deps; predicted original union is opaque indexer alone. Exclude owner controls/reference namespace; not actual full-link proof."}],
        "limits": {"compiler_jobs": 1, "preprocess_commands": 6, "preprocess_total_s": 30,
                   "compile_commands": 10, "compile_total_s": 180, "nm_commands": 6,
                   "nm_total_s": 15, "links": 2, "link_total_s": 30,
                   "native_selector_processes": 24, "native_total_s": 30,
                   "total_wall_s": 300, "GPU_jobs": 0, "full_links": 0,
                   "full_regression_retries": 0, "automatic_retries": 0},
        "compile_accounting": {"owner_controls": 2, "helper_cells": 4, "reference_variants": 2,
                               "common_harness": 1, "separate_observer": 1},
        "nm_accounting": {"owner_controls": 2, "helper_cells": 4},
        "prediction_if_all_gates_pass": {"original_unresolved_union": [INDEXER], "is_measured_result": False},
        "currently_measured_original_unresolved_union": engine["remaining_original_symbol_union"],
        "reuse": "Seal-check qualified layer/head/engine artifacts without rebuilding/rerunning them. Source snippets/gates only this freeze; no native commands released/executed.",
        "stop": "Any identity, source, ownership, branch, state, symbol, row, process or timeout failure stops and retains the negative. No automatic continuation, reset seam, weaker oracle, extra provider or retry.",
        "scope_limit": "No actual GPU/HIP/backend call, inference gain, model transfer, opaque indexer layout change, integration, Make fixes, original link/regression/API/G3/G5 credit",
        "integration_blockers_retained": engine["remaining_integration_blockers"],
        "native_commands_executed_this_freeze": 0, "integrated": False, "G5": "HOLD"}
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scope": scope["id"], "six_original_names": HYBRID,
        "complete_function_count": len(FUNCTIONS), "external_storage_count": len(STORAGE),
        "private_auto_and_local_caches_preserved": True, "plan": plan["id"], "status": plan["status"],
        "build_cells": [r["id"] for r in matrix], "profiles_per_tier_on_binary": len(profiles()),
        "opaque_indexer_separate": INDEXER, "limits": plan["limits"],
        "native_commands": 0, "G5": "HOLD"}, indent=2))


if __name__ == "__main__":
    main()
