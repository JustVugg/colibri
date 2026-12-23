"""Freeze exact-object matched links; read/hash only, no native commands."""
import json
from pathlib import Path
import time

from analyze_v4_closure import sha, nm_symbols
from run_regression import OUT
from run_v4_head_closure import project


def commands(original, objects, providers):
    at = original.index("tests/test_deepseek_v4.c")
    end = original.index("-o")
    assert original[at + 1:end] == objects
    flags, libraries = original[:at], original[end + 2:]
    compile_command = flags + ["-MF", "common-test.o.d", "-c",
                               "tests/test_deepseek_v4.c", "-o", "common-test.o"]
    a = flags + ["common-test.o"] + objects + ["-o", "A-original.exe"] + libraries
    b = flags + ["common-test.o"] + objects + providers + ["-o", "B-provider.exe"] + libraries
    return compile_command, a, b


def main():
    start = time.monotonic()
    target = OUT / "V4-exact-object-link-plan.json"
    assert not target.exists(), "No overwrite or implicit replan"
    evidence = {}

    def load(name):
        path = OUT / name
        evidence[name] = sha(path)
        return json.loads(path.read_text())

    parent = load("V4-matched-link-plan.json")
    base = load("V4-symbol-closure-analysis.json")
    summary = load("V4-indexer-continuation-summary.json")
    continuation = load("V4-indexer-continuation-results.json")
    continuation_plan = load("V4-indexer-continuation-plan.json")
    negative = load("V4-indexer-closure-results.json")
    probe = load("V4-resident-preprocess-plan.json")
    assert summary["result_sha256"] == evidence["V4-indexer-continuation-results.json"]
    assert summary["plan_sha256"] == evidence["V4-indexer-continuation-plan.json"]
    assert not summary["recomputed_project_symbol_union"] and continuation["complete"]
    assert not negative["complete"]
    assert continuation_plan["raw_negative_sha256"] == evidence["V4-indexer-closure-results.json"]
    original = load("C-cache-continuation-results-v2.json")
    cache = Path(original["private_directory"]) / "c"
    inputs = {**base["native_input_seals"], **base["source_seals"]}
    for name, digest in inputs.items():
        assert sha(cache / name) == digest, "Original input drift: " + name
    records = []
    defined, required = set(), set()

    def add(path, output, digest, text=None, definitions=None, undefined=None, receipt=None):
        assert sha(path) == digest, "Object drift: " + str(path)
        d, u = nm_symbols(text) if text is not None else (set(definitions), set(undefined))
        assert not (project(d) & project(defined)), "Project export collision"
        defined.update(d)
        required.update(u)
        records.append({"source_path": str(path), "copy_as": output, "sha256": digest,
                        "receipt": receipt, "project_exports": sorted(project(d)),
                        "project_undefined": sorted(project(u))})

    for row in base["object_rows"]:
        add(cache / row["path"], row["path"], row["sha256"],
            definitions=row["definitions"], undefined=row["undefined"],
            receipt="V4-symbol-closure-analysis.json")
    assert len(records) == 18
    expected_a = sorted(project(required - defined))
    assert expected_a == base["object_project_symbols_unresolved"] and len(expected_a) == 11
    for summary_name, raw_name, key, suffix, artifact, dest, nm_key in (
        ("V4-helper-summary.json", "V4-helper-continuation-results.json", "continuation_sha256",
         "c", "COLI_V4_UNIT_LAYER_GPU_HELPERS.o", "provider-layer.o", "helper_nm"),
        ("V4-engine-config-summary.json", "V4-engine-config-qualification-results.json", "result_sha256",
         "", "candidate/engine-helper.o", "provider-engine.o", "helper_nm"),
        ("V4-hybrid-state-summary.json", "V4-hybrid-state-qualification-results.json", "result_sha256",
         "", "candidate/T1D1.o", "provider-hybrid.o", None)):
        s, r = load(summary_name), load(raw_name)
        assert s[key] == evidence[raw_name]
        directory = Path(r["private_directory"]) / suffix
        for name, digest in r["artifact_sha256"].items():
            assert sha(directory / name) == digest
        text = r[nm_key] if nm_key else r["cells"]["T1D1"]["nm"]
        add(directory / artifact, dest, r["artifact_sha256"][artifact], text=text, receipt=raw_name)
    head = load("V4-head-cache-closure-results.json")
    head_c = Path(head["private_directory"]) / "c"
    assert sha(head_c / "head-cache.d") == head["depfile_sha256"]
    add(head_c / "head-cache.o", "provider-head.o", head["object_sha256"],
        text=head["nm_stdout"], receipt="V4-head-cache-closure-results.json")
    index_c = Path(negative["private_directory"]) / "c"
    index = negative["objects"]["indexer"]
    assert sha(index_c / "indexer.o.d") == index["depfile_sha256"]
    assert sha(index_c.parent / "nm-indexer.log") == negative["steps"][1]["log_sha256"]
    add(index_c / "indexer.o", "provider-indexer.o", index["object_sha256"],
        text=index["nm"], receipt="V4-indexer-closure-results.json")
    comp_c = Path(continuation["private_directory"]) / "c"
    assert sha(comp_c / "compressor.o.d") == continuation["depfile_sha256"]
    add(comp_c / "compressor.o", "provider-compressor.o", continuation["object_sha256"],
        text=continuation["compressor_nm"], receipt="V4-indexer-continuation-results.json")
    assert len(records) == 24 and not project(required - defined)
    objects = [r["copy_as"] for r in records[:18]]
    providers = [r["copy_as"] for r in records[18:]]
    compile_command, a, b = commands(parent["original_link_command"], objects, providers)
    gcc = Path(parent["compiler"]["path"])
    assert sha(gcc) == parent["compiler"]["sha256"]
    root = gcc.parent.parent
    binaries = [gcc, Path(base["nm"]["path"]), root / "bin/ld.exe",
                root / "x86_64-w64-mingw32/bin/ld.exe",
                root / "libexec/gcc/x86_64-w64-mingw32/16.2.0/collect2.exe",
                root / "libexec/gcc/x86_64-w64-mingw32/16.2.0/cc1.exe"]
    tools = [{"path": str(p), "sha256": sha(p)} for p in binaries]
    libraries = []
    for pattern in ("**/libmingw32.a", "**/libmingwex.a", "**/libmsvcrt.a",
                    "**/libucrt.a", "**/libgcc.a", "**/libgcc_eh.a", "**/libgomp.a",
                    "**/libwinpthread.a", "**/libpthread.a", "**/libpsapi.a", "**/crt2.o"):
        libraries.extend({"path": str(p), "sha256": sha(p)} for p in sorted(root.glob(pattern)))
    assert libraries
    plan = {
        "id": "CASCADE-V4-EXACT-OBJECT-LINK-002", "status": "FROZEN_NOT_EXECUTED",
        "approval": "CASCADE-AUTH-20261129-001", "procedure": "ADAPTIVE_TRANSFER_DOE; private matched link discriminator",
        "extends_without_overwriting": "CASCADE-V4-MATCHED-LINK-001",
        "driver_sha256": sha(Path(__file__)), "evidence_sha256": evidence,
        "native_source_commit": base["native_source_commit"],
        "configuration": "Original Windows x86-64-v3/LTO=0 CPU test block; retain original final-host compile/link flags, not per-unit child-Make flags",
        "alternatives": [
            {"choice": "NO_CHANGE", "decision": "Retains negative and actual-link uncertainty at zero native cost"},
            {"choice": "sealed object A/B link only", "decision": "Selected smallest actual-link discriminator; one common test object"},
            {"choice": "rebuild providers/full Make or regression", "decision": "Rejected: unnecessary cost and outside this admission"},
            {"choice": "stubs, backend/precision flags, GC/LTO or ignored unresolveds", "decision": "Rejected: confounds closure with changed retention/semantics"}],
        "tool_seals": tools, "runtime_link_input_seals": libraries,
        "input_seals_from": "V4-symbol-closure-analysis.json native_input_seals + source_seals",
        "input_count_verified": len(inputs), "test_source": "tests/test_deepseek_v4.c",
        "test_source_sha256": inputs["tests/test_deepseek_v4.c"],
        "objects": records, "original_objects": objects, "provider_objects": providers,
        "excluded_objects": "No runtime/owner/reference/fixture/observer/T0/T1D0 controls or helper-check executables; only the six enumerated providers",
        "environment": probe["environment"],
        "environment_policy": "Same sanitized Windows system/path allowlist as sealed provider runs; prepend compiler bin. No inherited compiler flags/search overrides, CUDA/Vulkan variables or user selector overrides. Save actual environment before commands.",
        "private_isolation": "New approved-temp directory; byte-copy and hash all original inputs and24 objects there. Never write original cache, prior private directories, Dory or installed artifacts. Distinct outputs initially absent.",
        "compile_command": compile_command,
        "test_nm_command": [base["nm"]["path"], "-g", "--format=posix", "common-test.o"],
        "arms": [
            {"id": "A-original", "command": a,
             "prediction": "Nonzero exit, no timeout, exactly eleven distinct project undefined names; not a new native/runtime failure",
             "expected_project_undefined": expected_a},
            {"id": "B-provider", "command": b,
             "prediction": "Exit0, no timeout, nonempty x86-64 PE output; no runtime or correctness claim"}],
        "predictions_are_measured_results": False,
        "precommand_gates": [
            "Revalidate every evidence/tool/library/input/object seal, no drift fallback or alternate provider",
            "Recompute saved project export ownership and empty provider union; validate exact commands and full original flag order",
            "Compile unchanged test source once, hash object+depfile, run exactly one nm inspection",
            "Using saved object tables and fresh test table require no project export collisions and no additional missing project names; strong all-symbol duplicates are HOLD, weak/COMDAT must be distinguished",
            "Require A missing project-name set still exactly frozen eleven before links; if test object supplies one or adds another stop, do not adjust oracle"],
        "execution_order": "S0 identity/copy; S1 one common test compile/nm; S2 A-original link; S3 only after exact expected A failure, B-provider link",
        "matched_control": "Same byte-identical common-test.o, original18 object copies, flags/libraries/environment/cwd. B differs solely by six enumerated provider inputs and output pathname. Hash all inputs before/after both arms.",
        "diagnostics": "Preserve full stdout/stderr, exact commands/cwd/environment, elapsed times, exit/timed_out/owned-job-closed fields and all output hashes. Extract linker undefined project names without counting duplicate diagnostics.",
        "limits": {"compiler_jobs": 1, "test_compilations": 1, "provider_rebuilds": 0,
                   "nm_commands": 1, "preprocess_commands": 0, "compile_timeout_s": 45,
                   "nm_timeout_s": 5, "link_commands": 2, "link_timeout_per_arm_s": 30,
                   "total_wall_s": 125, "native_runs": 0, "GPU_jobs": 0,
                   "full_regression_retries": 0, "automatic_retries": 0},
        "stop": "Any drift, extra symbol/collision, timeout, compile/nm failure, A mismatch or B failure => HOLD; preserve raw output, no retry/augmentation/alternate library/flags/provider. Expected A failure alone allows B once.",
        "success_scope": "A exact expected failure plus B actual link success supports only private test-link provider closure. PE machine0x8664 inspected as bytes, never executed.",
        "postconditions": "Original/prior/current copied inputs unchanged, shared test object unchanged, no owned workers; no integration or installed artifacts/default change",
        "remaining_blockers": "Helper fixture Make gate, scratch prerequisite, resident owner codegen, snapshot ABI, native regression, Python negatives, partial G3, cross-model/recipient API/tools/cancellation/default/rollback remain open",
        "native_commands_this_freeze": 0, "integrated": False, "old_negative_waived": False,
        "native_regression_inventory_execution_credit": 0, "G5": "HOLD",
        "freeze_wall_s": time.monotonic() - start}
    target.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: plan[k] for k in ("id", "status", "input_count_verified",
        "native_commands_this_freeze", "limits", "predictions_are_measured_results", "G5")}, indent=2))


if __name__ == "__main__":
    main()
