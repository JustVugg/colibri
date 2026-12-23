"""Resolve repository-local source authority and freeze a scoped helper trial.

Read-only Git/source evidence; no native edits, builds, or implementation here.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import time

from analyze_v4_closure import LIVE, sha
from preprocess_v4_resident import definition_records
from run_regression import OUT, ROOT

NAMES = ["coli_v4_layer_gpu", "coli_v4_layer_gpu_set"]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8")


def main():
    started = time.monotonic()
    authority_path = OUT / "V4-source-authority.json"
    plan_path = OUT / "V4-helper-qualification-plan.json"
    assert not authority_path.exists() and not plan_path.exists(), "No overwrite"
    head = git("rev-parse", "HEAD").strip()
    tracked = git("ls-files").splitlines()
    generator = [p for p in tracked if "amalgamat" in p.lower()]
    split_sources = [p for p in tracked if Path(p).name == "deepseek_v4_layer.c"]
    generator_history = git("log", "--all", "--format=%H %s", "--",
                            "**/_amalgamate_v4.py", "**/deepseek_v4_layer.c")
    assert not generator and not split_sources and not generator_history.strip()
    # Retain actual commands/stdout, not just conclusions about repository history.
    checks = []
    for args in (
        ("log", "--no-merges", "-6", "--format=%H %s", "--", "c/deepseek_v4.c"),
        ("show", "7eb6addc853db51dc44f01b431c4672ffa0f6a0b", "--", "c/deepseek_v4.c"),
        ("show", "e88f4494c1b6640239981d60b5e4e7e12c199e0e", "--", "c/Makefile.deepseek-v4.units"),
        ("grep", "-n", "-i", "-E", "_amalgamate_v4|amalgamat", "--",
         "c/Makefile*", ".github/workflows", "docs/deepseek-v4.md")):
        checks.append({"command": ["git", *args], "stdout": git(*args), "exit_code": 0})
    source = (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8")
    docs = (ROOT / "docs/deepseek-v4.md").read_text(encoding="utf-8")
    assert "Production code is in `c/deepseek_v4.c`" in docs
    body_records = definition_records(source, NAMES)
    bodies = [{**{k: v for k, v in row.items() if k != "preprocessed_line"},
               "source_line": row["preprocessed_line"]} for row in body_records]
    previous = json.loads((OUT / "V4-resident-preprocess-evaluation.json").read_text())
    closure = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
    assert previous["minimal_repair_scope"]["remaining_original_unresolved_names"] == sorted(
        set(closure["object_project_symbols_unresolved"]) - set(NAMES))
    seals = {}
    for path in ("c/deepseek_v4.c", "c/deepseek_v4_internal.h", "c/deepseek_v4.h",
                 "c/Makefile", "c/Makefile.deepseek-v4", "c/Makefile.deepseek-v4.units",
                 "docs/deepseek-v4.md"):
        raw = subprocess.check_output(["git", "show", f"{head}:{path}"], cwd=ROOT)
        assert (ROOT / path).read_bytes().replace(b"\r\n", b"\n") == raw.replace(b"\r\n", b"\n")
        seals[path] = {"git_blob": git("rev-parse", f"{head}:{path}").strip(),
                       "git_blob_sha256": hashlib.sha256(raw).hexdigest()}
    donor_seals = {name: sha(LIVE / name) for name in
                   ("DORY_OPTIMISATION.pdl.json", "SEQUENTIAL_DOE.md", "CAUSAL_MODEL.md",
                    "OPTIMIZATION_LEDGER.md", "COORDINATION.md", "ROADMAP.md", "LANDSCAPE.md",
                    "TRANSFER_REGISTRY.json", "CALR_ROUTE.md", "WORKLOAD_MANIFEST.json")}
    authority = {
        "id": "CASCADE-V4-SOURCE-AUTHORITY-001", "source_commit": head,
        "driver_sha256": sha(Path(__file__)), "tracked_path_count": len(tracked),
        "tracked_generator_matches": generator, "tracked_split_source_matches": split_sources,
        "accessible_generator_history_command": ["git", "log", "--all", "--format=%H %s", "--",
                                                  "**/_amalgamate_v4.py", "**/deepseek_v4_layer.c"],
        "accessible_generator_history_stdout": generator_history,
        "checks": checks, "source_seals": seals, "live_donor_document_sha256": donor_seals,
        "decision": "Use checked-in c/deepseek_v4.c as repository-maintained production source; direct source/Make edits are the supported local route evidenced by docs, compile rules and history. Leave generated-labelled unit metadata untouched for this split.",
        "boundary": "Original generator/source fragments not recovered. No claim about inaccessible refs, upstream author intent, external generator availability, regenerated equality or canonical CALR/AST compliance.",
        "planned_edit_locus": ["c/deepseek_v4.c", "c/Makefile.deepseek-v4", "c/Makefile",
                              "c/tests/test_v4_layer_gpu_helpers.c"],
        "do_not_edit": ["c/Makefile.deepseek-v4.units", "c/deepseek_v4.h", "c/deepseek_v4_internal.h"],
        "original_accessor_definitions": bodies,
        "native_source_changes": 0, "compilations": 0, "links": 0, "GPU_jobs": 0,
        "wall_s": time.monotonic() - started, "G5": "HOLD"}
    authority_path.write_text(json.dumps(authority, indent=2) + "\n", encoding="utf-8")
    probe = json.loads((OUT / "V4-resident-preprocess-plan.json").read_text())
    plan = {
        "id": "CASCADE-V4-HELPER-QUALIFICATION-001", "status": "FROZEN_NOT_IMPLEMENTED_OR_EXECUTED",
        "authority_sha256": sha(authority_path),
        "prior_resident_evaluation_sha256": sha(OUT / "V4-resident-preprocess-evaluation.json"),
        "original_closure_sha256": sha(OUT / "V4-symbol-closure-analysis.json"),
        "procedure": "ADAPTIVE_TRANSFER_DOE; qualification dependency only, not a new performance candidate",
        "approval": "CASCADE-AUTH-20261129-001",
        "hypothesis": "Expose unchanged real GPU accessor bodies through a narrow helper unit, without resident layer load/free/data/plan/validate collisions or extra engine dependencies",
        "factor": "Translation-unit packaging only; hard-to-change source block. No workload/precision/backend/LTO/selector changes.",
        "alternatives": [
            {"option": "NO_CHANGE", "decision": "Retained runtime/default incumbent; preserves negative, no closure progress"},
            {"option": "whole resident object", "decision": "Rejected by five surviving preprocessor conflicts"},
            {"option": "shared real two-accessor region", "decision": "Selected for separately bounded source/correctness qualification only"},
            {"option": "copied production implementation, stubs, symbol renames, LTO/GC, no GPU tier", "decision": "Rejected as drift, concealment or configuration confound"}],
        "implementation_contract": {
            "source": "Move exactly the two frozen complete definitions to a shared region outside LAYER_RESIDENT, guarded by defined(COLI_V4_UNIT_LAYER_RESIDENT) || defined(COLI_V4_UNIT_LAYER_GPU_HELPERS). Include existing required headers. Do not rewrite expressions/signatures or leave duplicate definitions.",
            "resident_ownership": "LAYER_RESIDENT continues emitting each accessor exactly once, with identical bodies and all other original resident exports. Production target object list unchanged.",
            "make": "Explicit test-only helper object variable/rule or extend existing static-pattern target membership in Makefile.deepseek-v4; use same V4_FLAGS_STAMP/V4_DEPFLAGS and header dependencies. Parent test request and link list each include helper exactly once. Do not edit generated-labelled .units or production V4_TARGET_UNITS.",
            "allowed_native_edit_paths": authority["planned_edit_locus"],
            "phase": "Implement first in a new private approved-temp copy of sealed input; no failed-cache, installed, Dory or model writes. Review before repository runtime edit.",
            "source_oracle": "Verbatim LF-normalized function definitions equal authority evidence, including string literals; normalize line markers only for preprocessed comparison, never strip string contents"},
        "toolchain": {"compiler": probe["command"][0],
                      "compiler_sha256": json.loads((OUT / "V4-matched-link-plan.json").read_text())["compiler"]["sha256"],
                      "provider_flags_from": "V4-resident-preprocess-plan.json original_provider_command; actual child-Make flags, NOT final host-link flags",
                      "provider_plan_sha256": sha(OUT / "V4-resident-preprocess-plan.json"),
                      "environment": "Reuse probe allowlist; validate sealed linemarker system headers before reusing saved resident output. No CPATH/LIBRARY_PATH injection."},
        "stages": [
            {"id": "S0-source", "gate": "Exact allowed diff, two verbatim function bodies, unchanged public headers and units/target lists; anything else HOLD"},
            {"id": "S1-preprocess", "gate": "Preprocess candidate resident and helper only. Candidate resident export set and literal-preserving accessor tokens equal saved original -E output; helper emits exactly two external functions and none of five conflicting layer names. Include/flag drift HOLD."},
            {"id": "S2-symbols", "gate": "Compile helper with original child-Make flags. nm has exactly two defined strong project symbols, no undefined project symbols, no conflicting layer names; library dependencies retained for actual link."},
            {"id": "S3-reference", "gate": "Build original frozen accessor definitions as a separate reference object with reference-only symbol remapping; not a production alternative. Same headers/flags, only source-extraction and reference namespace differ."},
            {"id": "S4-behavior", "gate": "One deterministic CPU harness links candidate+reference. Compare return codes, pointer identity and complete gpu-array state after every operation. Exercise null weights/suffix; absent names; .weight and bare-name lookup; .weight precedence; first duplicate match; first/middle/last tensor positions; layer formatting; NULL handles; non-target sentinels; fallback; empty tensor list. No model/RNG/GPU access."},
            {"id": "S5-wiring", "gate": "Source and fake-compiler Make dependency checks show helper built/linked once and header/flags invalidation retained; production list and resident ownership unchanged. No full make or old failing link retry."}],
        "limits": {"parallel_compiler_jobs": 1, "max_preprocessor_commands": 2, "preprocess_total_s": 20,
                   "max_compile_commands": 3, "compile_total_s": 90,
                   "max_link_commands": 1, "link_timeout_s": 15, "native_helper_runs": 1,
                   "native_helper_timeout_s": 10, "fake_compiler_make_commands": 4,
                   "fake_make_total_s": 20, "total_wall_s": 180,
                   "full_regression_retries": 0, "GPU_jobs": 0, "automatic_retries": 0},
        "scope_limit": "Only two layer-GPU names; helper-native correctness is not native regression execution credit, full-link closure, model transfer, G3 completion, serving or G5.",
        "nine_separate_original_unresolved_names": previous["minimal_repair_scope"]["remaining_original_unresolved_names"],
        "stop": "Any source/identity/compile/symbol/behavior/wiring/timeout/owned-worker failure stops. Preserve failed receipts; no stubs, extra providers, implicit retries or full suite.",
        "rollback": "Private-copy experiment discarded only by explicit scoped cleanup after evidence preservation; installed/runtime/defaults stay NO_CHANGE. Repository integration requires reviewed exact diff.",
        "released_commands_this_turn": 0, "G5": "HOLD"}
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"authority": authority["id"], "tracked_generator_matches": generator,
                      "accessible_generator_history_matches": bool(generator_history.strip()),
                      "route": authority["decision"], "plan": plan["id"], "status": plan["status"],
                      "frozen_original_definitions": [r["symbol"] for r in bodies],
                      "remaining_unresolved": len(plan["nine_separate_original_unresolved_names"]),
                      "limits": plan["limits"], "native_source_changes": 0,
                      "compilations": 0, "links": 0, "G5": "HOLD"}, indent=2))


if __name__ == "__main__":
    main()
