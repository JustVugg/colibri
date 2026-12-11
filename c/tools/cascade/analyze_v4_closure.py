"""Read-only cached-symbol audit and conservative source dependency frontier.

Missing objects cannot have measured nm closure. Keep that boundary explicit;
the frozen successor requires exact object closure before either link arm.
"""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

from run_regression import OUT, ROOT

TOOLS = Path("C:/Users/giaco/AppData/Local/Temp/opencode/dory-tools/winlibs/mingw64/bin")
LIVE = ROOT.parent / "colibri-dory/docs/experiments/dory-native"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip_literals(text):
    return re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                  lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S)


def source_units(text):
    starts = list(re.finditer(r"(?m)^#ifdef (COLI_V4_UNIT_\w+)\s*$", text))
    return {m[1] + ".o": text[m.end(): starts[i + 1].start() if i + 1 < len(starts) else len(text)]
            for i, m in enumerate(starts)}


def source_exports(text):
    # Conservative lexical evidence, not a C/preprocessor symbol table.
    clean = strip_literals(text)
    functions = set(re.findall(
        r"(?m)^(?!static\b|typedef\b)[A-Za-z_][\w \t*]*\b(coli_\w+)\s*\([^;{}]*\)\s*\{", clean))
    aliases = set(re.findall(r"(?m)^#define\s+(coli_\w+)\b", clean))
    globals_ = set()
    for declaration in re.findall(r"(?m)^unsigned long long (g_v4_[^;]+);", clean):
        globals_.update(re.findall(r"\bg_v4_\w+\b", declaration))
    return (functions - aliases) | globals_


def nm_symbols(text):
    defined, required = set(), set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[1]) == 1:
            name, kind = parts[:2]
            if kind == "U":
                required.add(name)
            elif kind not in {"w", "v"}:
                defined.add(name)
    return defined, required


def source_frontier(units, initial_missing, supplied):
    exports = {name: source_exports(text) for name, text in units.items()}
    providers = {}
    for name, symbols in exports.items():
        for symbol in symbols:
            providers.setdefault(symbol, []).append(name)
    pending = set(initial_missing)
    selected, rounds, ambiguous = set(), [], {}
    while pending:
        added = set()
        for symbol in sorted(pending):
            choices = providers.get(symbol, [])
            if len(choices) == 1:
                if choices[0] not in selected:
                    added.add(choices[0])
            elif len(choices) > 1:
                ambiguous[symbol] = choices
        if not added:
            break
        selected.update(added)
        references = set()
        for name in added:
            references.update(re.findall(r"\b(?:coli_\w+|g_v4_\w+)\b", strip_literals(units[name])))
        available = supplied | set().union(*(exports[name] for name in selected))
        pending = (pending | references) - available
        rounds.append({"added_source_provider_objects": sorted(added),
                       "references_not_yet_supplied": sorted(pending)})
    return {"selected_source_provider_objects": sorted(selected), "rounds": rounds,
            "ambiguous_source_providers": ambiguous,
            "unmapped_or_header_local_identifiers": sorted(pending),
            "is_measured_missing_object_closure": False}


def main():
    started = time.monotonic()
    output = OUT / "V4-symbol-closure-analysis.json"
    plan_output = OUT / "V4-matched-link-plan.json"
    assert not output.exists() and not plan_output.exists()
    receipt_path = OUT / "C-cache-continuation-results-v2.json"
    result = json.loads(receipt_path.read_text())
    audit_path = OUT / "C-continuation-build-failure-audit-v2.json"
    audit = json.loads(audit_path.read_text())
    c = Path(result["private_directory"]) / "c"
    log = c.parent / "continue-C-v2-remaining-build.log"
    assert sha(log) == audit["private_log_sha256"]
    folded = re.sub(r"\\\r?\n[ \t]*", " ", log.read_text(encoding="utf-8", errors="replace"))
    command = next(shlex.split(line) for line in folded.splitlines()
                   if "-o tests/test_deepseek_v4.exe " in line)
    objects = [word for word in command if word.endswith(".o")]
    nm = TOOLS / "nm.exe"
    object_rows = []
    supplied, required = set(), set()
    for name in objects:
        path = c / name
        raw = subprocess.run([str(nm), "-g", "-P", str(path)], capture_output=True,
                             text=True, encoding="utf-8", check=True, timeout=10)
        definitions, undefined = nm_symbols(raw.stdout)
        supplied.update(definitions)
        required.update(undefined)
        object_rows.append({"path": name, "sha256": sha(path),
                            "nm_stdout_sha256": hashlib.sha256(raw.stdout.encode()).hexdigest(),
                            "definitions": sorted(definitions), "undefined": sorted(undefined)})
    project_missing = sorted(s for s in required - supplied if s.startswith(("coli_", "g_v4_")))
    assert project_missing == audit["undefined_symbols"], (project_missing, audit["undefined_symbols"])
    units = source_units((c / "deepseek_v4.c").read_text(encoding="utf-8"))
    units["expert_store_registry.o"] = (c / "expert_store_registry.c").read_text(encoding="utf-8")
    frontier = source_frontier(units, project_missing, supplied)
    for row in audit["source_provider_map"]:
        assert row["symbol"] in source_exports(units[row["guarded_unit"] + ".o"])
    candidate = frontier["selected_source_provider_objects"]
    assert not (set(candidate) & set(objects)), "Do not replace already linked variants"
    overlaps = {name: sorted(source_exports(units[name]) & supplied) for name in candidate
                if source_exports(units[name]) & supplied}
    frontier["potential_duplicate_exports_with_retained_objects"] = overlaps
    source_paths = ["deepseek_v4.c", "deepseek_v4.h", "deepseek_v4_internal.h",
                    "expert_store_registry.c", "expert_store_registry.h", "Makefile",
                    "Makefile.deepseek-v4", "Makefile.deepseek-v4.units", "tests/test_deepseek_v4.c"]
    seals = {name: sha(c / name) for name in source_paths}
    # Pin every depfile-discovered header as well as sources, not only umbrella headers.
    native_seals = {str(p.relative_to(c)).replace("\\", "/"): sha(p)
                    for p in sorted(c.rglob("*")) if p.is_file() and p.suffix in {".c", ".h", ".inc"}}
    live = {}
    for name in ("DORY_OPTIMISATION.pdl.json", "SEQUENTIAL_DOE.md", "CAUSAL_MODEL.md",
                 "OPTIMIZATION_LEDGER.md", "COORDINATION.md", "ROADMAP.md", "LANDSCAPE.md",
                 "TRANSFER_REGISTRY.json", "CALR_ROUTE.md", "WORKLOAD_MANIFEST.json"):
        path = LIVE / name
        live[name] = {"available": path.exists(), "sha256": sha(path) if path.exists() else None}
    analysis = {
        "id": "CASCADE-V4-SYMBOL-CLOSURE-001",
        "source_receipt_sha256": sha(receipt_path), "corrected_audit_sha256": sha(audit_path),
        "native_source_commit": result["source_commit"], "analysis_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "analyzer_sha256": sha(Path(__file__)),
        "nm": {"path": str(nm), "sha256": sha(nm), "version": subprocess.check_output(
            [str(nm), "--version"], text=True).splitlines()[0]},
        "object_rows": object_rows, "object_project_symbols_unresolved": project_missing,
        "nonproject_undefined_not_library_verified": sorted(
            s for s in required - supplied if s not in project_missing),
        "source_frontier": frontier, "live_dory_document_seals": live,
        "scope": "Exact nm closure among existing link objects only; missing-unit transitivity is a conservative lexical source frontier, not preprocessor/codegen/link proof. Test source is not compiled in this analysis.",
        "source_seals": seals, "native_input_seals": native_seals,
        "new_compilations": 0, "new_links": 0, "native_test_executions": 0, "GPU_jobs": 0,
        "wall_s": time.monotonic() - started, "G5": "HOLD"}
    output.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    plan = {
        "id": "CASCADE-V4-MATCHED-LINK-001", "status": "FROZEN_CONDITIONAL_NOT_EXECUTED",
        "analysis_sha256": sha(output), "approval": "CASCADE-AUTH-20261129-001",
        "purpose": "Discriminate missing test-link provider closure in the exact Windows/LTO=0 block, not inference speed or G5 completion",
        "alternatives": [
            {"choice": "NO_CHANGE", "decision": "Retain negative; no cost, no qualification progress"},
            {"choice": "add provider dependencies to private link only", "decision": "Conditional smallest causal test; no repository repair yet"},
            {"choice": "enable LTO/GC, disable backend or stub symbols", "decision": "Rejected: changes code retention/semantics instead of qualifying provider wiring"},
            {"choice": "full-regression retry", "decision": "Rejected until matched link evidence"}],
        "private_isolation": "New approved-temp directory; copy sealed inputs/objects, never write into original failed cache, installed artifacts or Dory",
        "configuration": "Original exact compiler/flags, LTO=0, no CUDA/Vulkan/Metal compilation, no extra defines except original per-unit selection",
        "compiler": {"path": command[0], "sha256": sha(Path(command[0]))},
        "original_link_command": command,
        "provisional_additional_objects": candidate,
        "source_admission": "HOLD for compiling the entire lexical frontier: inactive code, local/header identifiers and potential duplicate providers must first be pruned by exact-configuration preprocessing. This is a frozen staged test, not permission for a blind object sweep.",
        "exact_closure_admission": [
            "Verify analysis, original object, compiler and all native input seals before commands",
            "Treat source frontier as over-approximation, including inactive branches and locals, never as an exact compile/link dependency list",
            "Preprocess only frozen frontier units with exact original macros/flags, retain linemarkers/output hashes, resolve source ambiguities and prune inactive or duplicate variant providers before compilation; unresolved ambiguity is HOLD",
            "Compile test source once with original link-command compile flags into one private object; use that identical object in both arms",
            "Build only the preprocessor-admitted subset of the frozen missing-provider list with original compile flags and per-unit define; registry has no per-unit define",
            "Run nm on all private objects; require every strong undefined project symbol supplied exactly once, no new or ambiguous project symbols and no duplicate strong definitions. Header-local/inactive lexical identifiers need not appear in actual nm tables",
            "If actual closure needs anything outside frozen list, any compiler failure/timeout/drift/duplicate is HOLD; do not add units or retry",
            "Record system-library unresolved names separately; only actual link success can qualify those"],
        "matched_link_arms": [
            {"id": "A-original", "inputs": "same private test object plus original sealed object list and original link flags",
             "expected": "Nonzero exit with same eleven project undefined names, no unexpected project names"},
            {"id": "B-provider-closure", "inputs": "A plus exact nm-qualified frozen provider objects; only output pathname differs otherwise",
             "expected": "Exit0, no timeout, owned job retired, valid x86-64 PE"}],
        "limits": {"compiler_jobs": 1, "max_compilations": len(candidate) + 1,
                   "max_preprocessor_commands": len(candidate), "preprocess_total_s": 60,
                   "max_link_commands": 2, "compile_per_command_s": 90,
                   "compile_total_s": 600, "link_per_arm_s": 60, "total_wall_s": 810,
                   "native_test_executions": 0, "GPU_jobs": 0, "automatic_retries": 0},
        "stop": "No full Make invocation, no runtime test, no source/Make repair, no model/server start. Any failed admission stops both links. Preserve all raw negatives and costs.",
        "decision": "Only A matched failure plus B successful link supports a narrow test-dependency repair proposal; neither arm proves baseline default build, correctness, performance or G5.",
        "G5": "HOLD; Python negatives, native execution and recipient API/tools/cancel/default/rollback remain open"}
    plan_output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"existing_objects_inspected": len(object_rows),
                      "exact_existing_project_unresolved": project_missing,
                      "source_frontier_additional_object_count": len(candidate),
                      "source_frontier_rounds": [r["added_source_provider_objects"] for r in frontier["rounds"]],
                      "source_ambiguous_providers": frontier["ambiguous_source_providers"],
                      "source_potential_duplicate_providers": sorted(overlaps),
                      "unmapped_or_header_local_identifier_count": len(frontier["unmapped_or_header_local_identifiers"]),
                      "plan": plan["id"], "plan_sha256": sha(plan_output),
                      "limits": plan["limits"], "new_compilations": 0, "new_links": 0,
                      "wall_s": analysis["wall_s"], "G5": "HOLD"}, indent=2))


if __name__ == "__main__":
    main()
