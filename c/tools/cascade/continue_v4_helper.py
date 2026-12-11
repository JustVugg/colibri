"""Bounded unused-stage continuation after a diagnosed checker false positive.

Original failure and original driver are immutable. No repeated preprocessing.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from analyze_v4_closure import sha, source_exports, strip_literals, nm_symbols
from freeze_v4_helper import NAMES
from preprocess_v4_resident import definition_records
from qualify_v4_helper import OBJ, UTIL, pp_tokens
from run_regression import ROOT, OUT, OwnedJob


def external_functions(text):
    """Filter candidate function definitions by their full declaration prefix.

    Not a full C parser. Exact object nm remains the subsequent export oracle.
    Handles split-line static/inline/attributes in included headers.
    """
    text = re.sub(r"(?m)^#.*$", "", text)
    clean = strip_literals(text)
    exports, internal = set(), set()
    for name in source_exports(text):
        pattern = r"(?m)^[A-Za-z_][\w \t*]*\b" + re.escape(name) + r"\s*\([^;{}]*\)\s*\{"
        matches = list(re.finditer(pattern, clean))
        assert len(matches) == 1, ("Ambiguous function", name)
        match = matches[0]
        start = max(clean.rfind(";", 0, match.start()), clean.rfind("}", 0, match.start())) + 1
        prefix = clean[start:match.end()]
        (internal if re.search(r"\bstatic\b", prefix) else exports).add(name)
    return exports, internal


def main():
    target = OUT / "V4-helper-continuation-results.json"
    plan_path = OUT / "V4-helper-continuation-plan.json"
    assert not target.exists() and not plan_path.exists(), "No retry or overwrite"
    start = time.monotonic()
    raw_path = OUT / "V4-helper-qualification-results.json"
    raw = json.loads(raw_path.read_text())
    assert not raw["complete"] and raw["error"]["message"] == "Extra helper exports"
    assert raw["compilations"] == raw["links"] == raw["native_helper_runs"] == 0
    assert len(raw["steps"]) == 2 and all(r["exit_code"] == 0 and not r["timed_out"] for r in raw["steps"])
    private = Path(raw["private_directory"])
    c = private / "c"
    assert sha(ROOT / "c/tools/cascade/qualify_v4_helper.py") == raw["driver_sha256"]
    probe = json.loads((OUT / "V4-resident-preprocess-plan.json").read_text())
    old_c = Path(probe["private_directory"]) / "c"
    helper = (c / "candidate-helper.i").read_text()
    candidate = (c / "candidate-resident.i").read_text()
    original = (old_c / "resident.i").read_text()
    helper_exports, helper_internal = external_functions(helper)
    assert helper_exports == set(NAMES) and helper_internal == {"coli_load_fail"}
    assert external_functions(candidate)[0] == external_functions(original)[0]
    for a, b in zip(definition_records(candidate, NAMES), definition_records(original, NAMES)):
        assert pp_tokens(a["definition"]) == pp_tokens(b["definition"])
    # Check the actual header annotation, not merely a broad function whitelist.
    assert re.search(r"static inline __attribute__\(\(noreturn\)\).*?\nvoid coli_load_fail\(",
                     re.sub(r"(?m)^#.*$", "", helper))
    source_eval = json.loads((OUT / "V4-resident-preprocess-evaluation.json").read_text())
    for name, digest in source_eval["linemarker_input_sha256"].items():
        path = Path(name)
        assert sha(path if path.is_absolute() else old_c / path) == digest
    authority = json.loads((OUT / "V4-source-authority.json").read_text())
    bodies = [r["definition"] for r in authority["original_accessor_definitions"]]
    assert [r["definition"] for r in definition_records((c / "deepseek_v4.c").read_text(), NAMES)] == bodies
    frozen_plan = json.loads((OUT / "V4-helper-qualification-plan.json").read_text())
    assert sha(OUT / "V4-helper-qualification-plan.json") == raw["plan_sha256"]
    cc = frozen_plan["toolchain"]["compiler"]
    assert sha(Path(cc)) == frozen_plan["toolchain"]["compiler_sha256"]
    original_cache = Path(json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())["private_directory"]) / "c"
    closure = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
    for row in closure["object_rows"]:
        assert sha(original_cache / row["path"]) == row["sha256"]
    seals = {name: sha(c / name) for name in ("deepseek_v4.c", "Makefile", "Makefile.deepseek-v4",
             "Makefile.deepseek-v4.units", "deepseek_v4_internal.h", "deepseek_v4.h",
             "candidate-resident.i", "candidate-helper.i", "tests/test_v4_layer_gpu_helpers.c")}
    plan = {
        "id": "CASCADE-V4-HELPER-CONTINUE-002", "extends": "V4-helper-qualification-plan.json",
        "raw_negative_sha256": sha(raw_path), "original_plan_sha256": raw["plan_sha256"],
        "driver_sha256": sha(Path(__file__)),
        "justification": "Saved -E output proves coli_load_fail is split-line static inline; old line-only source checker misclassified it. Preserve failed receipt. Correct declaration-prefix classification agrees with annotations; exact nm gate still required. No native source change or repeated command.",
        "saved_output_seal_scope": "Private candidate/output seals recorded during post-failure admission, not retrospectively claimed as original-driver checkpoints",
        "private_input_seals": seals, "limits": {"preprocess_commands": 0, "compile_commands": 3,
            "compile_total_s": 90, "links": 1, "link_timeout_s": 15, "helper_runs": 1,
            "helper_timeout_s": 10, "fake_make_commands": 4, "fake_make_total_s": 20,
            "total_wall_s": 120, "GPU_jobs": 0, "full_regression_retries": 0, "automatic_retries": 0},
        "stop": "Any gate/timeout fails closed with no further continuation automatically; no whole-link or full-regression build.",
        "G5": "HOLD"}
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    report = {"id": plan["id"], "plan_sha256": sha(plan_path), "original_negative_sha256": sha(raw_path),
        "private_directory": str(private), "complete": False,
        "stages": {"S0-source": True, "S1-preprocess": True},
        "helper_preprocessed_exports": sorted(helper_exports),
        "excluded_static_header_definition": sorted(helper_internal),
        "resident_exports": sorted(external_functions(candidate)[0]),
        "steps": [], "compilations": 0, "links": 0, "native_helper_runs": 0,
        "preprocess_commands": 0, "fake_make_commands": 0, "GPU_jobs": 0,
        "full_regression_retries": 0, "old_negatives_waived": False, "G5": "HOLD"}
    budgets = {"compile": 90, "link": 15, "native": 10, "make": 20, "inspect": 10}
    spent = {family: 0.0 for family in budgets}
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(probe["environment"])
    env["PATH"] = str(Path(cc).parent) + os.pathsep + str(UTIL) + os.pathsep + env["PATH"]

    def checkpoint():
        report["wall_s"] = time.monotonic() - start
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def run(command, label, family, cwd=c):
        log = private / (label + ".log")
        assert not log.exists(), "Preserve prior outputs"
        remaining = min(120 - (time.monotonic() - start), budgets[family] - spent[family])
        assert remaining > 0, "Frozen budget exhausted"
        job, proc, timed_out = OwnedJob(), None, False
        began = time.monotonic()
        try:
            with log.open("wb") as stream:
                proc = subprocess.Popen([str(x) for x in command], cwd=cwd, env=env,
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
        wall = time.monotonic() - began
        spent[family] += wall
        report["steps"].append({"command": [str(x) for x in command], "label": label,
            "family": family, "exit_code": proc.returncode, "timed_out": timed_out,
            "owned_job_closed": True, "wall_s": wall, "log_sha256": sha(log)})
        checkpoint()
        assert proc.returncode == 0 and not timed_out, "HOLD, no retry: " + label
        return log.read_text(encoding="utf-8", errors="replace")

    def flags(source, output):
        words = list(probe["original_provider_command"])
        words[words.index("-DCOLI_V4_UNIT_LAYER")] = "-DCOLI_V4_UNIT_LAYER_GPU_HELPERS"
        words[words.index("deepseek_v4.c")] = source
        words[words.index("-o") + 1] = output
        words[words.index("-MF") + 1] = output + ".d"
        return words

    checkpoint()
    try:
        report["compilations"] += 1
        run(flags("deepseek_v4.c", OBJ), "continue-compile-helper", "compile")
        nm = Path(cc).with_name("nm.exe")
        assert sha(nm) == closure["nm"]["sha256"]
        symbols = run([nm, "-g", "-P", OBJ], "continue-helper-symbols", "inspect")
        defined, required = nm_symbols(symbols)
        assert {s for s in defined if s.startswith(("coli_", "g_v4_"))} == set(NAMES)
        assert not {s for s in required if s.startswith(("coli_", "g_v4_"))}
        report["helper_nm"] = symbols
        report["stages"]["S2-symbols"] = True
        (c / "helper-reference.c").write_text(
            '#include "deepseek_v4_internal.h"\n#include <stdio.h>\n#include <string.h>\n' +
            "\n\n".join(bodies) + "\n", encoding="utf-8")
        command = flags("helper-reference.c", "reference.o")
        command[1:1] = ["-Dcoli_v4_layer_gpu=reference_layer_gpu",
                        "-Dcoli_v4_layer_gpu_set=reference_layer_gpu_set"]
        report["compilations"] += 1
        run(command, "continue-compile-reference", "compile")
        report["stages"]["S3-reference"] = True
        command = flags("tests/test_v4_layer_gpu_helpers.c", "fixture.o")
        command[1:1] = ["-I."]
        report["compilations"] += 1
        run(command, "continue-compile-fixture", "compile")
        report["links"] += 1
        run([cc, OBJ, "reference.o", "fixture.o", "-o", "helper-check.exe", "-pthread",
             "-lm", "-fopenmp", "-static", "-lpsapi"], "continue-link-helper", "link")
        report["native_helper_runs"] += 1
        report["behavior"] = json.loads(run([c / "helper-check.exe"], "continue-helper-behavior", "native"))
        assert report["behavior"]["matched"] and report["behavior"]["checks"] > 10000
        report["stages"]["S4-behavior"] = True
        fake = private / "fake-make"
        assert not fake.exists()
        fake.mkdir()
        for path in c.iterdir():
            if path.is_file() and (path.suffix in {".c", ".h", ".inc"} or path.name.startswith("Makefile")):
                shutil.copy2(path, fake / path.name)
        (fake / "fakecc.sh").write_text(
            '#!/bin/sh\nprintf "%s\\n" "$*" >> calls.log\nout=\ndep=\n'
            'while [ "$#" -gt 0 ]; do case "$1" in -o) out="$2"; shift;; -MF) dep="$2"; shift;; esac; shift; done\n'
            '[ -n "$out" ] || exit 2\n: > "$out"\n'
            '[ -z "$dep" ] || printf "%s: deepseek_v4_internal.h\\n" "$out" > "$dep"\n', encoding="utf-8")
        base_make = [UTIL / "make.exe", "-f", "Makefile.deepseek-v4", "OS=Windows_NT",
                     "SHELL=" + str(UTIL / "sh.exe"), "CC=sh ./fakecc.sh", OBJ]
        counts = []
        for index in range(4):
            if index == 2:
                os.utime(fake / "deepseek_v4_internal.h", (time.time() + 2, time.time() + 2))
            if index == 3:
                os.utime(fake / "deepseek_v4_internal.h", (time.time() - 100, time.time() - 100))
                os.utime(fake / OBJ, (time.time() - 10, time.time() - 10))
            report["fake_make_commands"] += 1
            run(base_make + (["EXTRA_CFLAGS=-DCASCADE_HELPER_DEP_PROBE=1"] if index == 3 else []),
                "continue-fake-make-" + str(index), "make", fake)
            counts.append(len((fake / "calls.log").read_text().splitlines()))
        assert counts == [1, 1, 2, 3], counts
        report["fake_make_compile_counts"] = counts
        occurrences = (c / "Makefile").read_text().count("$(V4_LAYER_GPU_TEST_OBJ)")
        assert occurrences == 2
        report["parent_helper_request_and_link_occurrences"] = occurrences
        for name in ("Makefile.deepseek-v4.units", "deepseek_v4.h", "deepseek_v4_internal.h"):
            assert sha(c / name) == sha(original_cache / name)
        old_child = (original_cache / "Makefile.deepseek-v4").read_text()
        new_child = (c / "Makefile.deepseek-v4").read_text()
        for variable in ("TARGET_OBJS", "TEST_UNIT_OBJS", "V4_OBJS"):
            expression = r"(?m)^" + variable + r" = .*$"
            assert re.search(expression, old_child)[0] == re.search(expression, new_child)[0]
        report["stages"]["S5-wiring"] = True
        report["original_objects_unchanged"] = all(sha(original_cache / row["path"]) == row["sha256"]
                                                  for row in closure["object_rows"])
        assert report["original_objects_unchanged"]
        assert all(sha(c / name) == digest for name, digest in seals.items())
        report["artifact_sha256"] = {name: sha(c / name) for name in
            (OBJ, OBJ + ".d", "reference.o", "fixture.o", "helper-check.exe")}
        report["complete"] = True
        report["decision"] = "SCOPED_HELPER_PASS_PRIVATE_ONLY; no full-link/regression/G5 claim"
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({k: report.get(k) for k in ("id", "complete", "stages", "behavior",
             "fake_make_compile_counts", "compilations", "links", "native_helper_runs",
             "wall_s", "decision", "error", "G5")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
