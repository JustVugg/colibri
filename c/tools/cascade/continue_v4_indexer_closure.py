"""Guard-corrected unused-stage continuation; never rebuild/reinspect INDEXER."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from analyze_v4_closure import sha, nm_symbols, source_exports, source_units
from run_regression import OUT, OwnedJob
from run_v4_head_closure import project
from run_v4_indexer_closure import companion_admission


def corrected_exports(source, recorded_guard):
    """Derive both disabled names from the full source guard, not observed count."""
    assert recorded_guard in source
    disabled = source_exports(recorded_guard)
    assert disabled == {"coli_v4_indexer_reserve", "coli_v4_indexer_set_count"}
    public = source_exports(source_units(source)["COLI_V4_UNIT_INDEXER.o"])
    return sorted(public - disabled)


def main():
    plan_path = OUT / "V4-indexer-continuation-plan.json"
    target = OUT / "V4-indexer-continuation-results.json"
    assert not plan_path.exists() and not target.exists(), "No retry/overwrite"
    start = time.monotonic()
    report = {"id": "CASCADE-V4-INDEXER-CONTINUE-002", "complete": False,
              "stages": {}, "steps": [], "compile_commands": 0, "nm_commands": 0,
              "indexer_rebuilds": 0, "indexer_nm_reruns": 0, "preprocess_commands": 0,
              "links": 0, "native_runs": 0, "GPU_jobs": 0, "full_regression_retries": 0,
              "old_negative_waived": False, "integrated": False, "G5": "HOLD"}

    def checkpoint():
        report["wall_s"] = time.monotonic() - start
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    checkpoint()
    try:
        parent_path = OUT / "V4-indexer-closure-plan.json"
        parent = json.loads(parent_path.read_text())
        raw_path = OUT / "V4-indexer-closure-results.json"
        raw = json.loads(raw_path.read_text())
        evaluation_path = OUT / "V4-indexer-closure-evaluation.json"
        evaluation = json.loads(evaluation_path.read_text())
        assert raw["plan_sha256"] == sha(parent_path) == evaluation["plan_sha256"]
        assert sha(raw_path) == evaluation["raw_negative_sha256"]
        for filename, key in (("V4-indexer-scope.json", "scope_sha256"),
                              ("V4-helper-summary.json", "layer_summary_sha256"),
                              ("V4-engine-config-summary.json", "engine_summary_sha256"),
                              ("V4-hybrid-state-summary.json", "hybrid_summary_sha256")):
            assert sha(OUT / filename) == parent[key]
        assert not raw["complete"] and raw["error"]["message"] == "Unexpected project exports: indexer"
        assert raw["compile_commands"] == raw["nm_commands"] == 1
        assert all(s["exit_code"] == 0 and not s["timed_out"] and s["owned_job_closed"] for s in raw["steps"])
        original_c = Path(raw["private_directory"]) / "c"
        indexer = raw["objects"]["indexer"]
        assert sha(original_c / "indexer.o") == indexer["object_sha256"]
        assert sha(original_c / "indexer.o.d") == indexer["depfile_sha256"]
        saved_nm_log = original_c.parent / "nm-indexer.log"
        assert sha(saved_nm_log) == raw["steps"][1]["log_sha256"]
        assert saved_nm_log.read_text(encoding="utf-8") == indexer["nm"]
        assert not (original_c / "compressor.o").exists()
        source = (original_c / "deepseek_v4.c").read_text(encoding="utf-8")
        exports = corrected_exports(source, evaluation["source_guard_definition"])
        d_indexer, u_indexer = nm_symbols(indexer["nm"])
        assert sorted(project(d_indexer)) == exports
        assert project(d_indexer) == {parts[0] for line in indexer["nm"].splitlines()
                                    if len(parts := line.split()) >= 2 and parts[1] == "T"}
        assert "-DCOLI_VULKAN" not in parent["first_command"]
        assert raw["steps"][0]["command"] == parent["first_command"]
        assert raw["steps"][1]["command"] == parent["nm_commands"][0]
        closure = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        assert sha(OUT / "V4-symbol-closure-analysis.json") == parent["original_closure_sha256"]
        inputs = {**closure["native_input_seals"], **closure["source_seals"]}
        cache = Path(json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())["private_directory"]) / "c"
        for name, digest in inputs.items():
            assert sha(cache / name) == sha(original_c / name) == digest
        for row in closure["object_rows"]:
            assert sha(cache / row["path"]) == row["sha256"]
        defined = set().union(*(set(row["definitions"]) for row in closure["object_rows"]))
        required = set().union(*(set(row["undefined"]) for row in closure["object_rows"]))
        artifacts_verified = 0
        for summary_name, raw_name, key, suffix in (
            ("V4-helper-summary.json", "V4-helper-continuation-results.json", "continuation_sha256", "c"),
            ("V4-engine-config-summary.json", "V4-engine-config-qualification-results.json", "result_sha256", ""),
            ("V4-hybrid-state-summary.json", "V4-hybrid-state-qualification-results.json", "result_sha256", "")):
            summary = json.loads((OUT / summary_name).read_text())
            previous_path = OUT / raw_name
            assert sha(previous_path) == summary[key]
            previous = json.loads(previous_path.read_text())
            directory = Path(previous["private_directory"]) / suffix
            for name, digest in previous["artifact_sha256"].items():
                assert sha(directory / name) == digest
                artifacts_verified += 1
            text = previous["cells"]["T1D1"]["nm"] if "cells" in previous else previous["helper_nm"]
            d, u = nm_symbols(text)
            assert not (project(d) & project(defined))
            defined.update(d)
            required.update(u)
        head_path = OUT / "V4-head-cache-closure-results.json"
        assert sha(head_path) == parent["head_closure_sha256"]
        head = json.loads(head_path.read_text())
        head_c = Path(head["private_directory"]) / "c"
        assert sha(head_c / "head-cache.o") == head["object_sha256"]
        assert sha(head_c / "head-cache.d") == head["depfile_sha256"]
        d, u = nm_symbols(head["nm_stdout"])
        assert not (project(d) & project(defined))
        defined.update(d)
        required.update(u)
        assert not (project(d_indexer) & project(defined))
        missing = companion_admission(u_indexer, defined | d_indexer,
                                      parent["predictions"]["companion_export_admission_whitelist"])
        assert missing == evaluation["measured_new_indexer_project_dependencies"]
        assert missing, "No companion needed; stop rather than consume unused budget"
        defined.update(d_indexer)
        required.update(u_indexer)
        command = parent["conditional_companion_command"]
        nm_command = parent["nm_commands"][1]
        assert sha(Path(command[0])) == parent["compiler_sha256"]
        assert sha(Path(nm_command[0])) == parent["nm"]["sha256"]
        plan = {
            "id": report["id"], "extends": "V4-indexer-closure-plan.json",
            "approval": "CASCADE-AUTH-20261129-001", "parent_plan_sha256": sha(parent_path),
            "raw_negative_sha256": sha(raw_path), "evaluation_sha256": sha(evaluation_path),
            "driver_sha256": sha(Path(__file__)),
            "reason": "Original predicted export count missed set_count inside recorded Vulkan-only block. Source-derived correction removes both guarded names; no source/backend change or weakening to observed count. New distinct admission, old HOLD retained.",
            "corrected_indexer_exports": exports,
            "disabled_guarded_exports": sorted(source_exports(evaluation["source_guard_definition"])),
            "reused_indexer": {"object_sha256": indexer["object_sha256"],
                               "depfile_sha256": indexer["depfile_sha256"],
                               "saved_nm_log_sha256": raw["steps"][1]["log_sha256"]},
            "companion_admitted": True, "measured_admission_names": missing,
            "companion_export_whitelist": parent["predictions"]["companion_export_admission_whitelist"],
            "command": command, "nm_command": nm_command,
            "expected_compressor_project_exports": parent["predictions"]["compressor_project_exports"],
            "limits": {"compiler_jobs": 1, "compile_commands": 1, "compile_timeout_s": 30,
                       "nm_commands": 1, "nm_timeout_s": 5, "total_wall_s": 45,
                       "indexer_rebuilds": 0, "indexer_nm_reruns": 0, "links": 0,
                       "native_runs": 0, "GPU_jobs": 0, "full_regression_retries": 0,
                       "automatic_retries": 0},
            "private_copy": "New sealed original-source copy, COMPRESSOR output only; do not write old INDEXER directory/cache",
            "stop": "Any identity/export/dependency/collision/process/timeout mismatch stops, no new provider, continuation, retry or full link.",
            "scope": "Corrected saved INDEXER admission plus unused COMPRESSOR object-only closure. Empty project union would not prove actual link, library/numerical/snapshot correctness or G5.",
            "old_negative_waived": False, "integrated": False, "G5": "HOLD"}
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        report.update(plan_sha256=sha(plan_path), raw_negative_sha256=sha(raw_path),
                      corrected_indexer_exports=exports, measured_admission_names=missing,
                      companion_admitted=True, qualified_artifacts_verified=artifacts_verified + 2,
                      original_inputs_verified=len(inputs), retained_objects_verified=len(closure["object_rows"]))
        report["stages"]["S0-corrected-cached-admission"] = True
        checkpoint()
        private = Path(tempfile.mkdtemp(prefix="cascade-v4-indexer-continue-",
                                       dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
        c = private / "c"
        for name, digest in inputs.items():
            dest = c / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache / name, dest)
            assert sha(dest) == digest
        report["private_directory"] = str(private)
        probe = json.loads((OUT / "V4-resident-preprocess-plan.json").read_text())
        assert sha(OUT / "V4-resident-preprocess-plan.json") == parent["provider_plan_sha256"]
        keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
                "appdata", "localappdata", "userprofile", "programdata"}
        env = {k: v for k, v in os.environ.items() if k.lower() in keep}
        env.update(probe["environment"])
        env["PATH"] = str(Path(command[0]).parent) + os.pathsep + env["PATH"]

        def run(words, label, cap):
            remaining = min(cap, 45 - (time.monotonic() - start))
            assert remaining > 0, "Continuation budget exhausted"
            log = private / (label + ".log")
            assert not log.exists()
            began, proc, job, timed_out = time.monotonic(), None, OwnedJob(), False
            try:
                with log.open("wb") as stream:
                    proc = subprocess.Popen(words, cwd=c, env=env,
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
            report["steps"].append({"command": words, "label": label, "exit_code": proc.returncode,
                "timed_out": timed_out, "owned_job_closed": True, "wall_s": time.monotonic() - began,
                "log_sha256": sha(log)})
            checkpoint()
            assert proc.returncode == 0 and not timed_out, "HOLD, no retry: " + label
            return log.read_text(encoding="utf-8", errors="replace")

        checkpoint()
        report["compile_commands"] += 1
        run(command, "compile-compressor", 30)
        report["nm_commands"] += 1
        text = run(nm_command, "nm-compressor", 5)
        d_comp, u_comp = nm_symbols(text)
        report.update(compressor_nm=text, compressor_project_exports=sorted(project(d_comp)),
                      compressor_project_undefined=sorted(project(u_comp)),
                      object_sha256=sha(c / "compressor.o"), depfile_sha256=sha(c / "compressor.o.d"))
        checkpoint()
        assert sorted(project(d_comp)) == plan["expected_compressor_project_exports"]
        assert project(d_comp) == {parts[0] for line in text.splitlines()
                                  if len(parts := line.split()) >= 2 and parts[1] == "T"}
        assert not (project(d_comp) & project(defined)), "Export collision"
        defined.update(d_comp)
        required.update(u_comp)
        remainder = sorted(project(required - defined))
        report["recomputed_project_union"] = remainder
        report["nonproject_union_not_link_verified"] = sorted((required - defined) - project(required - defined))
        checkpoint()
        assert not remainder, "Uncovered project dependencies; no new provider"
        report["stages"]["S1-companion"] = True
        report["stages"]["S2-project-union"] = True
        assert all(sha(c / name) == digest for name, digest in inputs.items())
        assert all(sha(cache / row["path"]) == row["sha256"] for row in closure["object_rows"])
        assert sha(original_c / "indexer.o") == indexer["object_sha256"]
        assert sha(raw_path) == plan["raw_negative_sha256"]
        report.update(original_objects_unchanged=True, all_copied_inputs_unchanged=True,
                      reused_indexer_object_unchanged=True, raw_negative_unchanged=True,
                      complete=True, decision="PROJECT_SYMBOL_UNION_CLOSED_BY_UNUSED_STAGE; no actual full link/integration/regression/G5")
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({key: report.get(key) for key in ("id", "complete", "stages", "companion_admitted",
            "compile_commands", "nm_commands", "indexer_rebuilds", "indexer_nm_reruns",
            "compressor_project_exports", "recomputed_project_union", "raw_negative_unchanged",
            "wall_s", "decision", "error", "G5")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
