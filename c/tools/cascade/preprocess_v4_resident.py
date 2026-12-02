"""One frozen provider-preprocessing discriminator; never compiles or links."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import time

from analyze_v4_closure import sha, source_exports, strip_literals
from run_regression import OUT, ROOT, OwnedJob


def provider_command(original):
    """Keep captured child-Make flags, not the different test-host flags."""
    command = list(original)
    assert command.count("-c") == 1
    assert command.count("-DCOLI_V4_UNIT_LAYER") == 1
    command[command.index("-c")] = "-E"
    command[command.index("-DCOLI_V4_UNIT_LAYER")] = "-DCOLI_V4_UNIT_LAYER_RESIDENT"
    command[command.index("-o") + 1] = "resident.i"
    command[command.index("-MF") + 1] = "resident.d"
    return command


def definition_records(text, names):
    """Record actual definition signatures and balanced bodies, not prototypes."""
    clean = strip_literals(text)
    rows = []
    for name in sorted(names):
        matches = list(re.finditer(
            r"(?m)^[A-Za-z_][\w \t*]*\b" + re.escape(name) + r"\s*\([^;{}]*\)\s*\{", clean))
        assert len(matches) == 1, (name, "expected one external definition", len(matches))
        match = matches[0]
        depth, end = 1, match.end()
        while depth and end < len(clean):
            depth += (clean[end] == "{") - (clean[end] == "}")
            end += 1
        assert depth == 0, "unclosed definition"
        snippet = text[match.start():end]
        rows.append({"symbol": name, "preprocessed_line": text.count("\n", 0, match.start()) + 1,
                     "definition_sha256": hashlib.sha256(snippet.encode()).hexdigest(),
                     "definition": snippet})
    return rows


def main():
    target = OUT / "V4-resident-preprocess-results.json"
    freeze_path = OUT / "V4-resident-preprocess-plan.json"
    assert not target.exists() and not freeze_path.exists(), "No implicit retry/overwrite"
    began = time.monotonic()
    parent_path = OUT / "V4-matched-link-plan.json"
    parent = json.loads(parent_path.read_text())
    analysis_path = OUT / "V4-symbol-closure-analysis.json"
    analysis = json.loads(analysis_path.read_text())
    assert parent["analysis_sha256"] == sha(analysis_path)
    original = json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())
    cache = Path(original["private_directory"]) / "c"
    log = cache.parent / "continue-C-v2-remaining-build.log"
    assert sha(log) == original["steps"][1]["log_sha256"]
    commands = [shlex.split(line) for line in log.read_text(encoding="utf-8").splitlines()
                if "-DCOLI_V4_UNIT_LAYER -c deepseek_v4.c -o COLI_V4_UNIT_LAYER.o" in line]
    assert len(commands) == 1, "Unambiguous actual provider compile command required"
    command = provider_command(commands[0])
    assert sha(Path(command[0])) == parent["compiler"]["sha256"]
    for name, digest in {**analysis["native_input_seals"], **analysis["source_seals"]}.items():
        assert sha(cache / name) == digest, "input drift: " + name
    for row in analysis["object_rows"]:
        assert sha(cache / row["path"]) == row["sha256"], "retained object drift"
    private = Path(tempfile.mkdtemp(prefix="cascade-v4-resident-",
                                   dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
    c = private / "c"
    for name in analysis["native_input_seals"]:
        dest = c / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cache / name, dest)
        assert sha(dest) == analysis["native_input_seals"][name]
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CC=command[0], OS="Windows_NT",
               OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1", COLI_CUDA="0",
               COLI_CUDA_CHAIN="0", DORY_CPU_SAMPLE_RADIX="1", USAGE_SAVE="0")
    env["PATH"] = str(Path(command[0]).parent) + os.pathsep + env["PATH"]
    freeze = {
        "id": "CASCADE-V4-RESIDENT-PREPROCESS-001", "parent_plan_sha256": sha(parent_path),
        "analysis_sha256": sha(analysis_path), "driver_sha256": sha(Path(__file__)),
        "original_provider_command": commands[0], "command": command,
        "command_scope": "Captured child-Make unit flags preserved; replace only LAYER with LAYER_RESIDENT, -c with -E, and private -o/-MF paths. GPU_TIER is host preprocessing, no backend compilation/execution.",
        "private_directory": str(private), "limits": {"preprocess_commands": 1, "timeout_s": 15,
            "compilations": 0, "links": 0, "native_executions": 0, "GPU_jobs": 0, "retries": 0},
        "environment": {k: v for k, v in env.items() if k.upper() not in {"PATH", "USERPROFILE", "APPDATA", "LOCALAPPDATA"}},
        "environment_scope": "Same allowlisted policy as continuation; no CPATH/C_INCLUDE_PATH/GCC_EXEC_PREFIX/LIBRARY_PATH injection. Current system headers, not historical-byte reconstruction.",
        "expected_duplicates": ["coli_v4_layer_data", "coli_v4_layer_plan", "coli_v4_layer_validate"],
        "stop": "Any duplicate definition surviving preprocessing stops additive matched plan BEFORE any compilation/link; do not inspect other units by running commands."}
    freeze_path.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    report = {"id": freeze["id"], "plan_sha256": sha(freeze_path), "complete": False,
              "native_source_commit": original["source_commit"],
              "source_files_verified": len(analysis["native_input_seals"]),
              "retained_objects_verified": len(analysis["object_rows"]),
              "steps": [], "compilations": 0, "links": 0, "native_executions": 0,
              "GPU_jobs": 0, "old_negatives_waived": False, "G5": "HOLD"}

    def checkpoint():
        report["wall_s"] = time.monotonic() - began
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    checkpoint()
    try:
        job, proc, timed_out = OwnedJob(), None, False
        log_path = private / "preprocess.log"
        started = time.monotonic()
        try:
            with log_path.open("wb") as stream:
                proc = subprocess.Popen(command, cwd=c, env=env, stdout=stream, stderr=subprocess.STDOUT)
                job.assign(proc)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    timed_out = True
        finally:
            job.close()
            if proc is not None:
                proc.wait(timeout=10)
        report["steps"].append({"command": command, "exit_code": proc.returncode,
                                "timed_out": timed_out, "owned_job_closed": True,
                                "wall_s": time.monotonic() - started, "log_sha256": sha(log_path)})
        checkpoint()
        assert proc.returncode == 0 and not timed_out, "Preprocess failure; no retry"
        pp = (c / "resident.i").read_text(encoding="utf-8")
        exports = source_exports(pp)
        layer = next(r for r in analysis["object_rows"] if r["path"] == "COLI_V4_UNIT_LAYER.o")
        duplicates = sorted(set(layer["definitions"]) & exports)
        assert duplicates == freeze["expected_duplicates"], ("Unexpected preprocessing result; HOLD", duplicates)
        records = definition_records(pp, duplicates)
        header_paths = {name for name in re.findall(r'^# \d+ "([^"]+)"', pp, re.M)
                        if name not in {"<built-in>", "<command-line>"}}
        headers = {}
        for name in sorted(header_paths):
            path = Path(name)
            if not path.is_absolute():
                path = c / path
            assert path.is_file(), "Unresolved linemarker provenance: " + name
            headers[name] = sha(path)
        report.update(preprocessed_sha256=sha(c / "resident.i"),
                      depfile_sha256=sha(c / "resident.d"), linemarker_input_sha256=headers,
                      preprocessed_external_function_names=sorted(exports),
                      duplicate_definitions=records,
                      required_gpu_helpers_survive=sorted(exports & {"coli_v4_layer_gpu", "coli_v4_layer_gpu_set"}),
                      original_objects_unchanged=all(sha(cache / r["path"]) == r["sha256"]
                                                     for r in analysis["object_rows"]),
                      private_objects_produced=[str(p.relative_to(c)) for p in c.rglob("*.o")],
                      decision="STOP_BEFORE_COMPILATION: duplicate layer definitions survive exact provider preprocessing; blind additive repair rejected",
                      matched_link_arms_executed=0, complete=True)
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({k: report.get(k) for k in
                          ("id", "complete", "steps", "decision", "required_gpu_helpers_survive",
                           "original_objects_unchanged", "private_objects_produced", "compilations",
                           "links", "native_executions", "wall_s", "error", "G5")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
