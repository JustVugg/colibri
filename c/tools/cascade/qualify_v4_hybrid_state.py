"""One frozen complete hybrid-state private qualification; no integration."""
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from analyze_v4_closure import sha, nm_symbols, source_exports, strip_literals
from freeze_v4_hybrid_state import FUNCTIONS, STORAGE, DECLARATIONS
from preprocess_v4_resident import definition_records
from qualify_v4_engine_config import symbol_table
from qualify_v4_helper import pp_tokens
from run_regression import ROOT, OUT, OwnedJob
from run_v4_head_closure import project


def shared_text(scope):
    return ('#include "deepseek_v4_internal.h"\n#include <stdlib.h>\n' +
        "\n".join(DECLARATIONS) + "\n\n" +
        "\n\n".join(row["definition"] for row in scope["function_definitions"]) + "\n")


def external_project_functions(text):
    """Function-only view; global storage is checked independently by real nm."""
    text = re.sub(r"(?m)^#.*$", "", text)
    clean = strip_literals(text)
    external = set()
    for name in source_exports(text):
        if not name.startswith("coli_"):
            continue
        matches = list(re.finditer(r"(?m)^[A-Za-z_][\w \t*]*\b" + re.escape(name) +
                                   r"\s*\([^;{}]*\)\s*\{", clean))
        assert len(matches) == 1, ("Ambiguous function declaration", name)
        match = matches[0]
        start = max(clean.rfind(";", 0, match.start()), clean.rfind("}", 0, match.start())) + 1
        if not re.search(r"\bstatic\b", clean[start:match.end()]):
            external.add(name)
    return external


def split_source(source, scope, guard):
    snippets = [r["definition"] for r in scope["function_definitions"]] + DECLARATIONS
    for snippet in snippets:
        assert source.count(snippet) == 1, "Ambiguous source move"
        source = source.replace(snippet, "", 1)
    anchor = "#ifdef COLI_V4_UNIT_BLOCK_HYBRID\n"
    assert source.count(anchor) == 1
    return source.replace(anchor, "#if " + guard + "\n" + shared_text(scope) + "#endif\n\n" + anchor, 1)


def tagged_nm(text, filename):
    prefix = filename + ":"
    return "\n".join(line[len(prefix):].lstrip() for line in text.splitlines() if line.startswith(prefix)) + "\n"


def main():
    target = OUT / "V4-hybrid-state-qualification-results.json"
    assert not target.exists(), "No retry/overwrite"
    start = time.monotonic()
    plan_path = OUT / "V4-hybrid-state-qualification-plan.json"
    plan = json.loads(plan_path.read_text())
    report = {"id": plan["id"], "plan_sha256": sha(plan_path), "driver_sha256": sha(Path(__file__)),
              "complete": False, "stages": {}, "steps": [], "cells": {}, "profiles": [],
              "preprocess_commands": 0, "compile_commands": 0, "nm_commands": 0,
              "links": 0, "native_selector_processes": 0, "GPU_jobs": 0, "full_links": 0,
              "full_regression_retries": 0, "integrated": False,
              "old_negatives_waived": False, "G5": "HOLD"}

    def checkpoint():
        report["wall_s"] = time.monotonic() - start
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    checkpoint()
    try:
        for name, key in (("V4-hybrid-state-scope.json", "scope_sha256"),
                          ("V4-engine-config-summary.json", "engine_summary_sha256"),
                          ("V4-head-cache-closure-results.json", "head_closure_sha256"),
                          ("V4-symbol-closure-analysis.json", "original_closure_sha256"),
                          ("V4-helper-summary.json", "layer_summary_sha256"),
                          ("V4-resident-preprocess-plan.json", "provider_plan_sha256")):
            assert sha(OUT / name) == plan[key], "Evidence drift: " + name
        scope = json.loads((OUT / "V4-hybrid-state-scope.json").read_text())
        closure = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        probe = json.loads((OUT / "V4-resident-preprocess-plan.json").read_text())
        engine_summary = json.loads((OUT / "V4-engine-config-summary.json").read_text())
        engine_path = OUT / "V4-engine-config-qualification-results.json"
        assert sha(engine_path) == engine_summary["result_sha256"]
        engine = json.loads(engine_path.read_text())
        engine_dir = Path(engine["private_directory"])
        for name, digest in engine["artifact_sha256"].items():
            assert sha(engine_dir / name) == digest
        head = json.loads((OUT / "V4-head-cache-closure-results.json").read_text())
        head_c = Path(head["private_directory"]) / "c"
        assert sha(head_c / "head-cache.o") == head["object_sha256"]
        assert sha(head_c / "head-cache.d") == head["depfile_sha256"]
        layer_summary = json.loads((OUT / "V4-helper-summary.json").read_text())
        layer_path = OUT / "V4-helper-continuation-results.json"
        assert sha(layer_path) == layer_summary["continuation_sha256"]
        layer = json.loads(layer_path.read_text())
        for name, digest in layer["artifact_sha256"].items():
            assert sha(Path(layer["private_directory"]) / "c" / name) == digest
        cache = Path(json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())["private_directory"]) / "c"
        inputs = {**closure["native_input_seals"], **closure["source_seals"]}
        for name, digest in inputs.items():
            assert sha(cache / name) == digest
        for row in closure["object_rows"]:
            assert sha(cache / row["path"]) == row["sha256"]
        cc, nm = plan["toolchain"]["compiler"], plan["toolchain"]["nm"]["path"]
        assert sha(Path(cc)) == plan["toolchain"]["compiler_sha256"]
        assert sha(Path(nm)) == plan["toolchain"]["nm"]["sha256"]
        private = Path(tempfile.mkdtemp(prefix="cascade-v4-hybrid-",
                                       dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
        baseline, candidate = private / "baseline", private / "candidate"
        for directory in (baseline, candidate):
            for name, digest in inputs.items():
                dest = directory / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cache / name, dest)
                assert sha(dest) == digest
        original = (baseline / "deepseek_v4.c").read_text(encoding="utf-8")
        modified = split_source(original, scope, plan["implementation"]["shared_guard"])
        (candidate / "deepseek_v4.c").write_text(modified, encoding="utf-8")
        for row in definition_records(modified, FUNCTIONS):
            assert row["definition"] == next(r["definition"] for r in scope["function_definitions"] if r["symbol"] == row["symbol"])
        assert [name for name, digest in inputs.items() if sha(candidate / name) != digest] == ["deepseek_v4.c"]
        patch = "".join(difflib.unified_diff(original.splitlines(True), modified.splitlines(True),
                                           fromfile="a/c/deepseek_v4.c", tofile="b/c/deepseek_v4.c"))
        (private / "candidate.patch").write_text(patch, encoding="utf-8")
        q = candidate / "qualification"
        q.mkdir()
        ref_declarations = "\n".join(
            ["int reference_" + name + "(void);" for name in FUNCTIONS if name != "coli_v4_hot_split_auto"] +
            ["void reference_coli_v4_hot_split_auto(int on);"] +
            ["extern double reference_" + name + ";" for name in STORAGE[:2]] +
            ["extern unsigned long long reference_" + name + ";" for name in STORAGE[2:]])
        (q / "hybrid_oracle.h").write_text(
            '#include "../deepseek_v4_internal.h"\n' + ref_declarations + "\n"
            "void *observer_address(int ref, int index);\n"
            "void observer_store(int ref, int index, unsigned long long u, double d);\n"
            "double observer_double(int ref, int index);\n"
            "unsigned long long observer_unsigned(int ref, int index);\n"
            "void observer_increment(int ref, int index);\n", encoding="utf-8")
        fixture_paths = {}
        for name in ("v4_hybrid_fixture.c", "v4_hybrid_observer.c"):
            path = ROOT / "c/tools/cascade" / name
            shutil.copy2(path, q / name)
            fixture_paths[name] = sha(path)
        (q / "reference.c").write_text("#ifdef COLI_V4_GPU_TIER\n" + shared_text(scope) + "#endif\n",
                                        encoding="utf-8")
        # Reference includes are resolved from candidate using -I.; bodies remain verbatim.
        report.update(private_directory=str(private), native_source_commit=scope["native_source_commit"],
                      candidate_patch=patch, fixture_sha256=fixture_paths,
                      original_inputs_verified=len(inputs), retained_objects_verified=len(closure["object_rows"]))
        report["stages"]["S0-source"] = True
        keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
                "appdata", "localappdata", "userprofile", "programdata"}
        env = {k: v for k, v in os.environ.items() if k.lower() in keep}
        env.update(probe["environment"])
        env["PATH"] = str(Path(cc).parent) + os.pathsep + env["PATH"]
        limits = plan["limits"]
        caps = {"preprocess": 30, "compile": 180, "nm": 15, "link": 30, "native": 30}
        spent = {family: 0.0 for family in caps}

        def run(command, label, family, cwd=candidate, extra=None):
            remaining = min(caps[family] - spent[family], 300 - (time.monotonic() - start))
            assert remaining > 0, "Frozen budget exhausted"
            log = private / (label + ".log")
            assert not log.exists()
            began, proc, job, timed_out = time.monotonic(), None, OwnedJob(), False
            child_env = dict(env)
            for key, value in (extra or {}).items():
                if value is None:
                    child_env.pop(key, None)
                else:
                    child_env[key] = value
            try:
                with log.open("wb") as stream:
                    proc = subprocess.Popen(command, cwd=cwd, env=child_env,
                                            stdout=stream, stderr=subprocess.STDOUT)
                    job.assign(proc)
                    try:
                        proc.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        timed_out = True
            finally:
                job.close()
                if proc:
                    proc.wait(timeout=10)
            elapsed = time.monotonic() - began
            spent[family] += elapsed
            report["steps"].append({"command": command, "cwd": str(cwd), "label": label,
                "family": family, "exit_code": proc.returncode, "timed_out": timed_out,
                "owned_job_closed": True, "wall_s": elapsed, "log_sha256": sha(log)})
            checkpoint()
            assert proc.returncode == 0 and not timed_out, "HOLD, no continuation/retry: " + label
            return log.read_text(encoding="utf-8", errors="replace")

        def flags(unit, source_name, output, tier=1, dual=1, pp=False):
            words = [w for w in probe["original_provider_command"]
                     if w not in {"-DCOLI_V4_GPU_TIER", "-DCOLI_V4_EXPERIMENTAL_DUAL_EXPERT_LOADER"}]
            words[words.index("-DCOLI_V4_UNIT_LAYER")] = "-D" + unit
            words[words.index("deepseek_v4.c")] = source_name
            words[words.index("-MF") + 1] = output + ".d"
            words[words.index("-o") + 1] = output
            if tier:
                words.insert(1, "-DCOLI_V4_GPU_TIER")
            if dual:
                words.insert(1, "-DCOLI_V4_EXPERIMENTAL_DUAL_EXPERT_LOADER")
            if pp:
                words[words.index("-c")] = "-E"
            return words

        for directory, label in ((baseline, "original-owner"), (candidate, "candidate-owner")):
            report["preprocess_commands"] += 1
            run(flags(scope["owner"], "deepseek_v4.c", "owner.i", pp=True), "pp-" + label, "preprocess", directory)
        old_pp, new_pp = (baseline / "owner.i").read_text(), (candidate / "owner.i").read_text()
        assert external_project_functions(old_pp) == external_project_functions(new_pp)
        for a, b in zip(definition_records(old_pp, FUNCTIONS), definition_records(new_pp, FUNCTIONS)):
            assert pp_tokens(a["definition"]) == pp_tokens(b["definition"])
        # Storage ownership is ultimately checked in actual owner object symbol tables.
        owner_symbols = []
        for directory, label in ((baseline, "original-owner"), (candidate, "candidate-owner")):
            report["compile_commands"] += 1
            run(flags(scope["owner"], "deepseek_v4.c", "owner.o"), "compile-" + label, "compile", directory)
            report["nm_commands"] += 1
            text = run([nm, "-g", "-P", "owner.o"], "nm-" + label, "nm", directory)
            owner_symbols.append(text)
        assert symbol_table(owner_symbols[0]) == symbol_table(owner_symbols[1])
        assert nm_symbols(owner_symbols[0])[1] == nm_symbols(owner_symbols[1])[1]
        for name in FUNCTIONS:
            assert symbol_table(owner_symbols[0])[name] == "T"
        for name in STORAGE:
            assert symbol_table(owner_symbols[0])[name] == "B"
        report["owner_nm"] = {"original": owner_symbols[0], "candidate": owner_symbols[1]}
        report["stages"]["S2-owner"] = True
        remaps = ["-D" + name + "=reference_" + name for name in FUNCTIONS + STORAGE]
        for cell in plan["build_branch_matrix"]:
            label, tier, dual = cell["id"], cell["GPU_TIER"], cell["DUAL_EXPERT_LOADER"]
            report["preprocess_commands"] += 1
            run(flags(plan["implementation"]["helper_unit"], "deepseek_v4.c", label + ".i", tier, dual, True),
                "pp-" + label, "preprocess")
            text = (candidate / (label + ".i")).read_text()
            assert external_project_functions(text) == (set(FUNCTIONS) if tier else set())
            report["compile_commands"] += 1
            run(flags(plan["implementation"]["helper_unit"], "deepseek_v4.c", label + ".o", tier, dual),
                "compile-" + label, "compile")
            names = [label + ".o"]
            if tier:
                ref = flags(plan["implementation"]["helper_unit"], "qualification/reference.c", label + "-ref.o", tier, dual)
                ref[1:1] = ["-I.", *remaps]
                report["compile_commands"] += 1
                run(ref, "compile-ref-" + label, "compile")
                names.append(label + "-ref.o")
            report["nm_commands"] += 1
            tagged = run([nm, "-g", "-P", "-A", *names], "nm-" + label, "nm")
            symbols = tagged_nm(tagged, label + ".o")
            definitions, required = nm_symbols(symbols)
            assert sorted(definitions) == cell["helper_project_exports"]
            assert not project(required)
            assert not any(s.startswith(("dsv4_", "coli_cuda_", "coli_vk_")) for s in required)
            if tier:
                table = symbol_table(symbols)
                assert all(table[name] == "T" for name in FUNCTIONS)
                assert all(table[name] == "B" for name in STORAGE)
                reference = tagged_nm(tagged, label + "-ref.o")
                rd, ru = nm_symbols(reference)
                assert rd == {"reference_" + name for name in FUNCTIONS + STORAGE}
                assert ru == required
            else:
                assert not required
            report["cells"][label] = {"GPU_TIER": tier, "DUAL_EXPERT_LOADER": dual,
                "nm": symbols, "tagged_nm": tagged, "definitions": sorted(definitions),
                "undefined": sorted(required), "object_sha256": sha(candidate / (label + ".o"))}
        report["stages"]["S1-preprocess"] = True
        report["stages"]["S3-helper"] = True
        for source_name, output in (("v4_hybrid_fixture.c", "fixture.o"), ("v4_hybrid_observer.c", "observer.o")):
            report["compile_commands"] += 1
            run(flags(plan["implementation"]["helper_unit"], "qualification/" + source_name, output),
                "compile-" + output, "compile")
        for dual in (0, 1):
            cell = "T1D" + str(dual)
            report["links"] += 1
            run([cc, cell + ".o", cell + "-ref.o", "fixture.o", "observer.o", "-o", cell + ".exe",
                 "-pthread", "-lm", "-fopenmp", "-static", "-lpsapi"], "link-" + cell, "link")
        report["stages"]["S4-reference-fixture"] = True
        for dual in (0, 1):
            cell = "T1D" + str(dual)
            for row in plan["fresh_process_profiles"]:
                expected = row["independent_expected"]
                argv = [str(dual), str(expected["hybrid"]), str(int(expected["hot_uses_auto"])),
                        str(expected["hot_explicit"] or 0), str(expected["resident_dual1"]),
                        str(row["auto_before_first_call"])]
                report["native_selector_processes"] += 1
                result = json.loads(run([str(candidate / (cell + ".exe")), *argv],
                    "run-" + cell + "-" + row["id"], "native", extra=row["initial_env"]))
                report["profiles"].append({"cell": cell, "profile_id": row["id"],
                    "startup_env": row["initial_env"], "independent_expected": expected, "result": result})
                assert result["matched"] and result["checks"] > 0 and result["dual"] == dual
                checkpoint()
        report["stages"]["S5-fresh-process"] = True
        defined = set().union(*(set(row["definitions"]) for row in closure["object_rows"]))
        required = set().union(*(set(row["undefined"]) for row in closure["object_rows"]))
        for text in (layer["helper_nm"], head["nm_stdout"], engine["helper_nm"], report["cells"]["T1D1"]["nm"]):
            d, u = nm_symbols(text)
            assert not (project(defined) & project(d)), "New project export collision"
            defined.update(d)
            required.update(u)
        remaining = sorted(project(required - defined))
        assert remaining == plan["prediction_if_all_gates_pass"]["original_unresolved_union"]
        report["recomputed_original_symbol_union"] = remaining
        report["stages"]["S6-union"] = True
        assert all(sha(candidate / name) == digest for name, digest in inputs.items() if name != "deepseek_v4.c")
        assert all(sha(baseline / name) == digest for name, digest in inputs.items())
        assert all(sha(cache / row["path"]) == row["sha256"] for row in closure["object_rows"])
        assert all(report[key] <= limits[key] for key in
                   ("preprocess_commands", "compile_commands", "nm_commands", "links", "native_selector_processes"))
        report["original_objects_unchanged"] = True
        report["all_other_original_inputs_unchanged"] = True
        report["total_checks"] = sum(row["result"]["checks"] for row in report["profiles"])
        report["artifact_sha256"] = {str(p.relative_to(private)).replace("\\", "/"): sha(p)
            for directory in (baseline, candidate) for p in directory.iterdir()
            if p.suffix in {".o", ".exe", ".i", ".d"}}
        report["complete"] = True
        report["decision"] = "PRIVATE_HYBRID_STATE_PASS; opaque indexer alone in symbol union, not full-link/regression/G5"
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({key: report.get(key) for key in ("id", "complete", "stages",
            "preprocess_commands", "compile_commands", "nm_commands", "links", "native_selector_processes",
            "total_checks", "recomputed_original_symbol_union", "wall_s", "decision", "error", "G5")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
