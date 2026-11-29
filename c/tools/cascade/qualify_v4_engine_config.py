"""Execute the frozen unchanged-body engine-config private qualification once."""
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from analyze_v4_closure import sha, nm_symbols
from continue_v4_helper import external_functions
from freeze_v4_engine_config import NAME
from preprocess_v4_resident import definition_records
from qualify_v4_helper import pp_tokens
from run_regression import ROOT, OUT, OwnedJob
from run_v4_head_closure import project


def split_source(source, definition):
    assert source.count(definition) == 1
    shared = ("#if defined(COLI_V4_UNIT_RUNTIME) || defined(COLI_V4_UNIT_ENGINE_CONFIG_HELPER)\n"
              '#include "deepseek_v4_internal.h"\n\n' + definition + "\n#endif\n\n")
    source = source.replace(definition, "", 1)
    anchor = "#ifdef COLI_V4_UNIT_RUNTIME\n"
    assert source.count(anchor) == 1
    return source.replace(anchor, shared + anchor, 1)


def symbol_table(text):
    return {parts[0]: parts[1] for line in text.splitlines()
            if len(parts := line.split()) >= 2 and parts[0].startswith(("coli_", "g_v4_"))}


def main():
    target = OUT / "V4-engine-config-qualification-results.json"
    assert not target.exists(), "No implicit retry/overwrite"
    start = time.monotonic()
    plan_path = OUT / "V4-engine-config-qualification-plan.json"
    plan = json.loads(plan_path.read_text())
    report = {"id": plan["id"], "plan_sha256": sha(plan_path), "driver_sha256": sha(Path(__file__)),
              "complete": False, "stages": {}, "steps": [], "preprocess_commands": 0,
              "compile_commands": 0, "nm_commands": 0, "links": 0, "native_helper_runs": 0,
              "full_links": 0, "full_regression_retries": 0, "GPU_jobs": 0,
              "integrated": False, "old_negatives_waived": False, "G5": "HOLD"}

    def checkpoint():
        report["wall_s"] = time.monotonic() - start
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    checkpoint()
    try:
        for name, field in (("V4-engine-config-scope.json", "scope_sha256"),
                            ("V4-head-cache-closure-results.json", "head_closure_sha256"),
                            ("V4-symbol-closure-analysis.json", "original_closure_sha256"),
                            ("V4-helper-summary.json", "prior_helper_summary_sha256"),
                            ("V4-resident-preprocess-plan.json", "provider_plan_sha256")):
            assert sha(OUT / name) == plan[field], "Evidence drift: " + name
        scope = json.loads((OUT / "V4-engine-config-scope.json").read_text())
        closure = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        head = json.loads((OUT / "V4-head-cache-closure-results.json").read_text())
        probe = json.loads((OUT / "V4-resident-preprocess-plan.json").read_text())
        layer_summary = json.loads((OUT / "V4-helper-summary.json").read_text())
        layer_path = OUT / "V4-helper-continuation-results.json"
        assert sha(layer_path) == layer_summary["continuation_sha256"]
        layer = json.loads(layer_path.read_text())
        layer_c = Path(layer["private_directory"]) / "c"
        for name, digest in layer["artifact_sha256"].items():
            assert sha(layer_c / name) == digest
        head_c = Path(head["private_directory"]) / "c"
        assert sha(head_c / "head-cache.o") == head["object_sha256"]
        assert sha(head_c / "head-cache.d") == head["depfile_sha256"]
        original = json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())
        cache = Path(original["private_directory"]) / "c"
        inputs = {**closure["native_input_seals"], **closure["source_seals"]}
        for name, digest in inputs.items():
            assert sha(cache / name) == digest
        for row in closure["object_rows"]:
            assert sha(cache / row["path"]) == row["sha256"]
        cc, nm = plan["toolchain"]["compiler"], plan["toolchain"]["nm"]["path"]
        assert sha(Path(cc)) == plan["toolchain"]["compiler_sha256"]
        assert sha(Path(nm)) == plan["toolchain"]["nm"]["sha256"]
        private = Path(tempfile.mkdtemp(prefix="cascade-v4-engine-config-",
                                       dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
        baseline, candidate = private / "baseline", private / "candidate"
        for directory in (baseline, candidate):
            for name, digest in inputs.items():
                dest = directory / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cache / name, dest)
                assert sha(dest) == digest
        body = scope["original_accessor"]["definition"]
        source = (baseline / "deepseek_v4.c").read_text(encoding="utf-8")
        modified = split_source(source, body)
        (candidate / "deepseek_v4.c").write_text(modified, encoding="utf-8")
        assert definition_records(modified, [NAME])[0]["definition"] == body
        changed = [name for name, digest in inputs.items() if sha(candidate / name) != digest]
        assert changed == ["deepseek_v4.c"]
        patch = "".join(difflib.unified_diff(source.splitlines(True), modified.splitlines(True),
                                           fromfile="a/c/deepseek_v4.c", tofile="b/c/deepseek_v4.c"))
        (private / "candidate.patch").write_text(patch, encoding="utf-8")
        qualification = candidate / "qualification"
        qualification.mkdir()
        fixture = ROOT / "c/tools/cascade/v4_engine_config_fixture.c"
        shutil.copy2(fixture, qualification / "engine_config_check.c")
        (qualification / "reference.c").write_text(
            '#include "../deepseek_v4_internal.h"\n\n' + body + "\n", encoding="utf-8")
        report.update(private_directory=str(private), native_source_commit=original["source_commit"],
                      original_inputs_verified=len(inputs), retained_objects_verified=len(closure["object_rows"]),
                      candidate_patch=patch, fixture_sha256=sha(fixture),
                      original_accessor_sha256=scope["original_accessor"]["definition_sha256"])
        report["stages"]["S0-source"] = True
        keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
                "appdata", "localappdata", "userprofile", "programdata"}
        env = {k: v for k, v in os.environ.items() if k.lower() in keep}
        env.update(probe["environment"])
        env["PATH"] = str(Path(cc).parent) + os.pathsep + env["PATH"]
        caps = {"preprocess": 30, "compile": 120, "nm": 15, "link": 15, "native": 10}
        spent = {family: 0.0 for family in caps}

        def run(command, label, family, cwd):
            remaining = min(caps[family] - spent[family], 180 - (time.monotonic() - start))
            assert remaining > 0, "Frozen budget exhausted"
            log = private / (label + ".log")
            assert not log.exists()
            began, job, proc, timed_out = time.monotonic(), OwnedJob(), None, False
            try:
                with log.open("wb") as stream:
                    proc = subprocess.Popen(command, cwd=cwd, env=env,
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
            assert proc.returncode == 0 and not timed_out, "HOLD, no retry/continuation: " + label
            return log.read_text(encoding="utf-8", errors="replace")

        def command(unit, source_name, output, preprocess=False):
            words = list(probe["original_provider_command"])
            words[words.index("-DCOLI_V4_UNIT_LAYER")] = "-D" + unit
            words[words.index("deepseek_v4.c")] = source_name
            words[words.index("-MF") + 1] = output + ".d"
            words[words.index("-o") + 1] = output
            if preprocess:
                words[words.index("-c")] = "-E"
            return words

        for directory, unit, label in ((baseline, "COLI_V4_UNIT_RUNTIME", "original-runtime"),
                                       (candidate, "COLI_V4_UNIT_RUNTIME", "candidate-runtime"),
                                       (candidate, "COLI_V4_UNIT_ENGINE_CONFIG_HELPER", "helper")):
            report["preprocess_commands"] += 1
            run(command(unit, "deepseek_v4.c", label + ".i", True), "pp-" + label, "preprocess", directory)
        old_pp = (baseline / "original-runtime.i").read_text()
        new_pp = (candidate / "candidate-runtime.i").read_text()
        helper_pp = (candidate / "helper.i").read_text()
        assert external_functions(old_pp)[0] == external_functions(new_pp)[0]
        assert external_functions(helper_pp)[0] == {NAME}
        assert pp_tokens(definition_records(old_pp, [NAME])[0]["definition"]) == pp_tokens(
            definition_records(new_pp, [NAME])[0]["definition"])
        report["owner_preprocessed_exports"] = sorted(external_functions(old_pp)[0])
        report["helper_preprocessed_exports"] = sorted(external_functions(helper_pp)[0])
        report["stages"]["S1-preprocess"] = True
        owner_tables = []
        for directory, label in ((baseline, "original"), (candidate, "candidate")):
            report["compile_commands"] += 1
            run(command("COLI_V4_UNIT_RUNTIME", "deepseek_v4.c", "runtime.o"),
                "compile-" + label + "-runtime", "compile", directory)
            report["nm_commands"] += 1
            symbols = run([nm, "-g", "-P", "runtime.o"], "nm-" + label + "-runtime", "nm", directory)
            owner_tables.append(symbol_table(symbols))
            report[label + "_runtime_nm"] = symbols
            assert owner_tables[-1][NAME] == "T"
        assert owner_tables[0] == owner_tables[1], "Owner project symbol name/kind or undefined-set drift"
        report["owner_project_symbol_tables_equal"] = True
        report["stages"]["S2-owner-objects"] = True
        report["compile_commands"] += 1
        run(command("COLI_V4_UNIT_ENGINE_CONFIG_HELPER", "deepseek_v4.c", "engine-helper.o"),
            "compile-engine-helper", "compile", candidate)
        report["nm_commands"] += 1
        symbols = run([nm, "-g", "-P", "engine-helper.o"], "nm-engine-helper", "nm", candidate)
        defs, required = nm_symbols(symbols)
        assert defs == {NAME} and not required
        assert symbol_table(symbols) == {NAME: "T"}
        report["helper_nm"] = symbols
        retained_defs = set().union(*(set(r["definitions"]) for r in closure["object_rows"]))
        retained_required = set().union(*(set(r["undefined"]) for r in closure["object_rows"]))
        for old_symbols in (head["nm_stdout"], layer["helper_nm"]):
            d, u = nm_symbols(old_symbols)
            retained_defs.update(d)
            retained_required.update(u)
        assert not (retained_defs & defs)
        remaining = sorted(project((retained_required | required) - (retained_defs | defs)))
        assert remaining == plan["predicted_original_symbol_union_if_helper_passes"]
        report["recomputed_original_unresolved_after_object_union"] = remaining
        report["stages"]["S3-helper-object"] = True
        ref = command("COLI_V4_UNIT_ENGINE_CONFIG_HELPER", "qualification/reference.c", "reference.o")
        ref[1:1] = ["-Dcoli_v4_engine_config=reference_engine_config"]
        report["compile_commands"] += 1
        run(ref, "compile-reference", "compile", candidate)
        report["stages"]["S4-reference"] = True
        report["compile_commands"] += 1
        run(command("COLI_V4_UNIT_ENGINE_CONFIG_HELPER", "qualification/engine_config_check.c", "fixture.o"),
            "compile-fixture", "compile", candidate)
        report["links"] += 1
        run([cc, "engine-helper.o", "reference.o", "fixture.o", "-o", "engine-check.exe",
             "-pthread", "-lm", "-fopenmp", "-static", "-lpsapi"], "link-fixture", "link", candidate)
        report["native_helper_runs"] += 1
        behavior = json.loads(run([str(candidate / "engine-check.exe")], "run-fixture", "native", candidate))
        assert behavior["matched"] and behavior["checks"] > 0
        assert behavior["fixture_heap_bytes"] <= plan["limits"]["fixture_heap_cap_bytes"]
        report["behavior"] = behavior
        report["stages"]["S5-behavior"] = True
        assert all(sha(candidate / name) == digest for name, digest in inputs.items() if name != "deepseek_v4.c")
        assert all(sha(baseline / name) == digest for name, digest in inputs.items())
        assert all(sha(cache / row["path"]) == row["sha256"] for row in closure["object_rows"])
        report["original_objects_unchanged"] = True
        report["all_other_original_inputs_unchanged"] = True
        report["artifact_sha256"] = {
            "baseline/runtime.o": sha(baseline / "runtime.o"),
            **{"candidate/" + name: sha(candidate / name) for name in
               ("deepseek_v4.c", "runtime.o", "engine-helper.o", "engine-helper.o.d",
                "reference.o", "fixture.o", "engine-check.exe", "helper.i", "candidate-runtime.i")}}
        report["complete"] = True
        report["decision"] = "PRIVATE_ENGINE_CONFIG_QUALIFICATION_PASS; seven original symbols remain in union, not full-link/regression/G5"
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({k: report.get(k) for k in ("id", "complete", "stages",
            "owner_project_symbol_tables_equal", "helper_nm", "behavior",
            "recomputed_original_unresolved_after_object_union", "preprocess_commands",
            "compile_commands", "nm_commands", "links", "native_helper_runs",
            "wall_s", "decision", "error", "G5")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
