"""One frozen unchanged HEAD_CACHE compile/nm trial; no links or native runs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from analyze_v4_closure import sha, nm_symbols
from run_regression import ROOT, OUT, OwnedJob


def project(symbols):
    return {s for s in symbols if s.startswith(("coli_", "g_v4_"))}


def main():
    target = OUT / "V4-head-cache-closure-results.json"
    assert not target.exists(), "No implicit retry/overwrite"
    start = time.monotonic()
    plan_path = OUT / "V4-head-cache-closure-plan.json"
    plan = json.loads(plan_path.read_text())
    report = {"id": plan["id"], "plan_sha256": sha(plan_path),
              "driver_sha256": sha(Path(__file__)), "complete": False, "steps": [],
              "compile_commands": 0, "nm_commands": 0, "links": 0, "native_runs": 0,
              "preprocess_commands": 0, "GPU_jobs": 0, "full_regression_retries": 0,
              "old_negatives_waived": False, "integrated": False, "G5": "HOLD"}

    def checkpoint():
        report["wall_s"] = time.monotonic() - start
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    checkpoint()
    try:
        for path, field in (("V4-remaining-partition.json", "review_partition_sha256"),
                            ("V4-symbol-closure-analysis.json", "original_closure_sha256"),
                            ("V4-resident-preprocess-plan.json", "provider_plan_sha256"),
                            ("V4-helper-summary.json", "helper_summary_sha256")):
            assert sha(OUT / path) == plan[field], "Evidence drift: " + path
        closure = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        probe = json.loads((OUT / "V4-resident-preprocess-plan.json").read_text())
        helper_summary = json.loads((OUT / "V4-helper-summary.json").read_text())
        helper_path = OUT / "V4-helper-continuation-results.json"
        assert sha(helper_path) == helper_summary["continuation_sha256"]
        helper = json.loads(helper_path.read_text())
        helper_c = Path(helper["private_directory"]) / "c"
        for name, digest in helper["artifact_sha256"].items():
            assert sha(helper_c / name) == digest, "Helper artifact drift: " + name
        original = json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())
        cache = Path(original["private_directory"]) / "c"
        inputs = {**closure["native_input_seals"], **closure["source_seals"]}
        for name, digest in inputs.items():
            assert sha(cache / name) == digest, "Native input drift: " + name
        for row in closure["object_rows"]:
            assert sha(cache / row["path"]) == row["sha256"], "Retained object drift"
        cc = Path(plan["command"][0])
        nm = Path(plan["nm_command"][0])
        assert sha(cc) == plan["compiler_sha256"]
        assert sha(nm) == closure["nm"]["sha256"]
        private = Path(tempfile.mkdtemp(prefix="cascade-v4-head-",
                                       dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
        c = private / "c"
        for name, digest in inputs.items():
            dest = c / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache / name, dest)
            assert sha(dest) == digest, "Private copy drift: " + name
        report.update(private_directory=str(private), native_source_commit=original["source_commit"],
                      native_inputs_verified=len(inputs), retained_objects_verified=len(closure["object_rows"]),
                      helper_artifacts_verified=len(helper["artifact_sha256"]),
                      unchanged_source_sha256=sha(c / "deepseek_v4.c"))
        keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
                "appdata", "localappdata", "userprofile", "programdata"}
        env = {k: v for k, v in os.environ.items() if k.lower() in keep}
        env.update(probe["environment"])
        env["PATH"] = str(cc.parent) + os.pathsep + env["PATH"]

        def run(command, label, cap):
            remaining = min(cap, plan["limits"]["total_wall_s"] - (time.monotonic() - start))
            assert remaining > 0, "Frozen wall budget exhausted"
            log = private / (label + ".log")
            assert not log.exists()
            proc, timed_out, job = None, False, OwnedJob()
            began = time.monotonic()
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
            row = {"command": command, "label": label, "exit_code": proc.returncode,
                   "timed_out": timed_out, "owned_job_closed": True,
                   "wall_s": time.monotonic() - began, "log_sha256": sha(log)}
            report["steps"].append(row)
            checkpoint()
            assert row["exit_code"] == 0 and not timed_out, "HOLD, no retry: " + label
            return log.read_text(encoding="utf-8", errors="replace")

        checkpoint()
        report["compile_commands"] += 1
        run(plan["command"], "compile-head", plan["limits"]["compile_timeout_s"])
        report["nm_commands"] += 1
        symbols = run(plan["nm_command"], "nm-head", plan["limits"]["nm_timeout_s"])
        defined, required = nm_symbols(symbols)
        defs, undefs = project(defined), project(required)
        report.update(nm_stdout=symbols, project_definitions=sorted(defs),
                      project_undefined=sorted(undefs),
                      nonproject_undefined_not_link_verified=sorted(required - undefs),
                      object_sha256=sha(c / "head-cache.o"), depfile_sha256=sha(c / "head-cache.d"))
        checkpoint()
        assert sorted(defs) == plan["oracles"]["strong_project_definitions_exact"]
        strong = {line.split()[0] for line in symbols.splitlines()
                  if len(line.split()) >= 2 and line.split()[1] in set("ABCDGRST")}
        assert project(strong) == defs, "Weak/unknown definition is not strong proof"
        assert sorted(undefs) == plan["oracles"]["project_undefined_exact"]
        retained_defs = set().union(*(set(row["definitions"]) for row in closure["object_rows"]))
        retained_required = set().union(*(set(row["undefined"]) for row in closure["object_rows"]))
        helper_defs, helper_required = nm_symbols(helper["helper_nm"])
        assert not (defs & project(retained_defs | helper_defs)), "Export collision"
        assert undefs <= retained_defs, "New project dependency"
        providers = {name: [row["path"] for row in closure["object_rows"] if name in row["definitions"]]
                     for name in sorted(undefs)}
        assert providers == plan["oracles"]["project_undefined_covered_by_retained"]
        remainder = sorted(project((retained_required | helper_required | required) -
                                   (retained_defs | helper_defs | defined)))
        assert remainder == plan["oracles"]["recomputed_original_unresolved_after_object_union_expected"]
        assert all(sha(c / name) == digest for name, digest in inputs.items())
        assert all(sha(cache / row["path"]) == row["sha256"] for row in closure["object_rows"])
        report.update(project_undefined_sealed_providers=providers,
                      recomputed_original_unresolved_after_object_union=remainder,
                      project_export_collisions=[], all_copied_inputs_unchanged=True,
                      original_objects_unchanged=True,
                      scope="Measured object-symbol union only; no actual link, head-cache I/O/lifecycle, native regression or recipient result",
                      complete=True, decision="UNCHANGED_HEAD_OBJECT_CLOSURE_PASS; eight original names remain in symbol union, G5 HOLD")
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({k: report.get(k) for k in ("id", "complete", "compile_commands", "nm_commands",
            "project_definitions", "project_undefined", "project_undefined_sealed_providers",
            "recomputed_original_unresolved_after_object_union", "links", "native_runs",
            "original_objects_unchanged", "wall_s", "decision", "error", "G5")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
