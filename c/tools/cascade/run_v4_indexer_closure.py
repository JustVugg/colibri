"""Frozen unchanged INDEXER, with only measured-whitelisted COMPRESSOR admission."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from analyze_v4_closure import sha, nm_symbols
from run_regression import OUT, OwnedJob
from run_v4_head_closure import project


def companion_admission(undefined, defined, whitelist):
    missing = project(undefined - defined)
    assert missing <= set(whitelist), "Unplanned project dependency: " + repr(sorted(missing - set(whitelist)))
    return sorted(missing)


def main():
    target = OUT / "V4-indexer-closure-results.json"
    assert not target.exists(), "No retry/overwrite"
    start = time.monotonic()
    plan_path = OUT / "V4-indexer-closure-plan.json"
    plan = json.loads(plan_path.read_text())
    report = {"id": plan["id"], "plan_sha256": sha(plan_path), "driver_sha256": sha(Path(__file__)),
              "complete": False, "steps": [], "stages": {}, "objects": {},
              "compile_commands": 0, "nm_commands": 0, "preprocess_commands": 0,
              "links": 0, "native_runs": 0, "GPU_jobs": 0, "full_regression_retries": 0,
              "integrated": False, "old_negatives_waived": False, "G5": "HOLD"}

    def checkpoint():
        report["wall_s"] = time.monotonic() - start
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    checkpoint()
    try:
        for name, key in (("V4-indexer-scope.json", "scope_sha256"),
                          ("V4-hybrid-state-summary.json", "hybrid_summary_sha256"),
                          ("V4-head-cache-closure-results.json", "head_closure_sha256"),
                          ("V4-symbol-closure-analysis.json", "original_closure_sha256"),
                          ("V4-resident-preprocess-plan.json", "provider_plan_sha256"),
                          ("V4-engine-config-summary.json", "engine_summary_sha256"),
                          ("V4-helper-summary.json", "layer_summary_sha256")):
            assert sha(OUT / name) == plan[key], "Evidence drift: " + name
        closure = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        probe = json.loads((OUT / "V4-resident-preprocess-plan.json").read_text())
        inputs = {**closure["native_input_seals"], **closure["source_seals"]}
        original = json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())
        cache = Path(original["private_directory"]) / "c"
        for name, digest in inputs.items():
            assert sha(cache / name) == digest
        for row in closure["object_rows"]:
            assert sha(cache / row["path"]) == row["sha256"]
        defined = set().union(*(set(row["definitions"]) for row in closure["object_rows"]))
        required = set().union(*(set(row["undefined"]) for row in closure["object_rows"]))
        qualified_symbols = []
        artifacts_verified = 0
        for summary_name, raw_name, digest_key, path_suffix in (
            ("V4-helper-summary.json", "V4-helper-continuation-results.json", "continuation_sha256", "c"),
            ("V4-engine-config-summary.json", "V4-engine-config-qualification-results.json", "result_sha256", ""),
            ("V4-hybrid-state-summary.json", "V4-hybrid-state-qualification-results.json", "result_sha256", "")):
            summary = json.loads((OUT / summary_name).read_text())
            raw_path = OUT / raw_name
            assert sha(raw_path) == summary[digest_key]
            raw = json.loads(raw_path.read_text())
            directory = Path(raw["private_directory"]) / path_suffix
            for name, digest in raw["artifact_sha256"].items():
                assert sha(directory / name) == digest
                artifacts_verified += 1
            qualified_symbols.append(raw["cells"]["T1D1"]["nm"] if "cells" in raw else raw["helper_nm"])
        head = json.loads((OUT / "V4-head-cache-closure-results.json").read_text())
        head_c = Path(head["private_directory"]) / "c"
        assert sha(head_c / "head-cache.o") == head["object_sha256"]
        assert sha(head_c / "head-cache.d") == head["depfile_sha256"]
        artifacts_verified += 2
        qualified_symbols.append(head["nm_stdout"])
        for symbols in qualified_symbols:
            d, u = nm_symbols(symbols)
            assert not (project(d) & project(defined)), "Pre-existing project collision"
            defined.update(d)
            required.update(u)
        assert project(required - defined) == {"coli_v4_indexer_compressed_values"}
        assert sha(Path(plan["first_command"][0])) == plan["compiler_sha256"]
        assert sha(Path(plan["nm"]["path"])) == plan["nm"]["sha256"]
        private = Path(tempfile.mkdtemp(prefix="cascade-v4-indexer-",
                                       dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
        c = private / "c"
        for name, digest in inputs.items():
            dest = c / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache / name, dest)
            assert sha(dest) == digest
        report.update(private_directory=str(private), native_source_commit=original["source_commit"],
                      original_inputs_verified=len(inputs), retained_objects_verified=len(closure["object_rows"]),
                      qualified_artifacts_verified=artifacts_verified,
                      original_project_union_before=["coli_v4_indexer_compressed_values"])
        keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
                "appdata", "localappdata", "userprofile", "programdata"}
        env = {k: v for k, v in os.environ.items() if k.lower() in keep}
        env.update(probe["environment"])
        env["PATH"] = str(Path(plan["first_command"][0]).parent) + os.pathsep + env["PATH"]
        spent = {"compile": 0.0, "nm": 0.0}

        def run(command, label, family):
            limits = plan["limits"]
            cap = limits["compile_per_command_s"] if family == "compile" else limits["nm_per_command_s"]
            remaining = min(cap, limits["total_wall_s"] - (time.monotonic() - start))
            if family == "compile":
                remaining = min(remaining, limits["compile_total_s"] - spent[family])
            assert remaining > 0, "Frozen budget exhausted"
            log = private / (label + ".log")
            assert not log.exists()
            began, proc, job, timed_out = time.monotonic(), None, OwnedJob(), False
            try:
                with log.open("wb") as stream:
                    proc = subprocess.Popen(command, cwd=c, env=env,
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
            report["steps"].append({"command": command, "label": label, "family": family,
                "exit_code": proc.returncode, "timed_out": timed_out, "owned_job_closed": True,
                "wall_s": elapsed, "log_sha256": sha(log)})
            checkpoint()
            assert proc.returncode == 0 and not timed_out, "HOLD, no retry: " + label
            return log.read_text(encoding="utf-8", errors="replace")

        def object_trial(name, compile_command, nm_command, expected):
            report["compile_commands"] += 1
            run(compile_command, "compile-" + name, "compile")
            report["nm_commands"] += 1
            text = run(nm_command, "nm-" + name, "nm")
            d, u = nm_symbols(text)
            report["objects"][name] = {"nm": text, "project_definitions": sorted(project(d)),
                "project_undefined": sorted(project(u)), "all_undefined": sorted(u),
                "nonproject_undefined_not_link_verified": sorted(u - project(u)),
                "object_sha256": sha(c / (name + ".o")), "depfile_sha256": sha(c / (name + ".o.d"))}
            checkpoint()
            assert sorted(project(d)) == expected, "Unexpected project exports: " + name
            strong = {parts[0] for line in text.splitlines() if len(parts := line.split()) >= 2
                      and parts[1] in set("ABCDGRST")}
            assert project(strong) == project(d), "Non-strong provider"
            assert not (project(d) & project(defined)), "Export collision: " + name
            defined.update(d)
            required.update(u)
            return d, u

        checkpoint()
        d, u = object_trial("indexer", plan["first_command"], plan["nm_commands"][0],
                            plan["predictions"]["indexer_project_exports"])
        report["stages"]["S1-indexer"] = True
        missing = companion_admission(u, defined, plan["predictions"]["companion_export_admission_whitelist"])
        report["measured_new_indexer_project_dependencies"] = missing
        report["companion_admitted"] = bool(missing)
        report["companion_admission_basis"] = "Measured missing set within frozen export whitelist" if missing else "No missing dependency; skip"
        report["stages"]["S2-dependency"] = True
        checkpoint()
        if missing:
            object_trial("compressor", plan["conditional_companion_command"], plan["nm_commands"][1],
                         plan["predictions"]["compressor_project_exports"])
            report["stages"]["S3-companion"] = "PASS"
        else:
            report["stages"]["S3-companion"] = "NOT_NEEDED_NOT_EXECUTED"
        remaining = sorted(project(required - defined))
        report["recomputed_original_project_union"] = remaining
        report["nonproject_union_not_link_verified"] = sorted((required - defined) - project(required - defined))
        checkpoint()
        assert remaining == [], "New uncovered project dependencies, HOLD"
        report["stages"]["S4-union"] = True
        assert all(sha(c / name) == digest for name, digest in inputs.items())
        assert all(sha(cache / row["path"]) == row["sha256"] for row in closure["object_rows"])
        report["all_copied_inputs_unchanged"] = True
        report["original_objects_unchanged"] = True
        report["complete"] = True
        report["scope"] = "Measured project-symbol union only; no actual link, CRT resolution, layout/snapshot ABI, indexer/compressor correctness or native regression result"
        report["decision"] = "UNCHANGED_INDEXER_COMPRESSOR_PROJECT_UNION_CLOSED; full link/integration/G5 remain HOLD"
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({key: report.get(key) for key in ("id", "complete", "stages", "compile_commands",
            "nm_commands", "measured_new_indexer_project_dependencies", "companion_admitted",
            "recomputed_original_project_union", "links", "native_runs", "wall_s",
            "decision", "error", "G5")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
