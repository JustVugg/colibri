"""Execute frozen helper-only qualification in a generated private sealed copy."""
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from analyze_v4_closure import sha, source_exports, nm_symbols
from freeze_v4_helper import NAMES
from preprocess_v4_resident import definition_records
from run_regression import ROOT, OUT, OwnedJob

OBJ = "COLI_V4_UNIT_LAYER_GPU_HELPERS.o"
UTIL = Path("C:/Users/giaco/AppData/Local/Temp/opencode/dory-tools/w64devkit/bin")


def once(text, old, new):
    assert text.count(old) == 1, "Ambiguous private transformation: " + old[:80]
    return text.replace(old, new, 1)


def pp_tokens(text):
    """Ignore only line markers/spacing; string and character contents matter."""
    text = re.sub(r"(?m)^#.*$", "", text)
    return re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\w+|[^\s]', text)


def candidate_files(source, parent, child, bodies):
    for body in bodies:
        source = once(source, body, "")
    shared = ('#if defined(COLI_V4_UNIT_LAYER_RESIDENT) || defined(COLI_V4_UNIT_LAYER_GPU_HELPERS)\n'
              '#include "deepseek_v4_internal.h"\n#include <stdio.h>\n#include <string.h>\n\n' +
              "\n\n".join(bodies) + "\n#endif\n\n")
    source = once(source, "#ifdef COLI_V4_UNIT_LAYER_RESIDENT\n",
                  shared + "#ifdef COLI_V4_UNIT_LAYER_RESIDENT\n")
    child = once(child, "V4_BATCH_TEST_OBJ = COLI_V4_UNIT_NATIVE_QUANT_BATCH_TEST.o\n",
                 "V4_BATCH_TEST_OBJ = COLI_V4_UNIT_NATIVE_QUANT_BATCH_TEST.o\n"
                 "V4_LAYER_GPU_TEST_OBJ = " + OBJ + "\n")
    child = once(child, "$(V4_HOT_TEST_OBJ) $(V4_BATCH_TEST_OBJ) backend_loader_dsv4.o",
                 "$(V4_HOT_TEST_OBJ) $(V4_BATCH_TEST_OBJ) $(V4_LAYER_GPU_TEST_OBJ) backend_loader_dsv4.o")
    child = once(child, "$(TARGET_OBJS) $(TEST_UNIT_OBJS): %.o:",
                 "$(TARGET_OBJS) $(TEST_UNIT_OBJS) $(V4_LAYER_GPU_TEST_OBJ): %.o:")
    parent = once(parent, "V4_BATCH_TEST_OBJ = COLI_V4_UNIT_NATIVE_QUANT_BATCH_TEST.o\n",
                  "V4_BATCH_TEST_OBJ = COLI_V4_UNIT_NATIVE_QUANT_BATCH_TEST.o\n"
                  "V4_LAYER_GPU_TEST_OBJ = " + OBJ + "\n")
    parent = once(parent, "\t$(V4_BATCH_TEST_OBJ) \\\n\tCOLI_V4_UNIT_EXPERT_ROWS16.o",
                  "\t$(V4_BATCH_TEST_OBJ) \\\n\t$(V4_LAYER_GPU_TEST_OBJ) \\\n\tCOLI_V4_UNIT_EXPERT_ROWS16.o")
    parent = once(parent, "\t\t$(V4_BATCH_TEST_OBJ) \\\n\t\t$(V4_TEST_EXTRA_TARGETS)",
                  "\t\t$(V4_BATCH_TEST_OBJ) \\\n\t\t$(V4_LAYER_GPU_TEST_OBJ) \\\n\t\t$(V4_TEST_EXTRA_TARGETS)")
    return source, parent, child


def main():
    target = OUT / "V4-helper-qualification-results.json"
    assert not target.exists(), "No implicit retry/overwrite"
    start = time.monotonic()
    plan_path = OUT / "V4-helper-qualification-plan.json"
    plan = json.loads(plan_path.read_text())
    authority_path = OUT / "V4-source-authority.json"
    authority = json.loads(authority_path.read_text())
    assert sha(authority_path) == plan["authority_sha256"]
    closure_path = OUT / "V4-symbol-closure-analysis.json"
    assert sha(closure_path) == plan["original_closure_sha256"]
    closure = json.loads(closure_path.read_text())
    evaluation_path = OUT / "V4-resident-preprocess-evaluation.json"
    assert sha(evaluation_path) == plan["prior_resident_evaluation_sha256"]
    evaluation = json.loads(evaluation_path.read_text())
    probe_path = OUT / "V4-resident-preprocess-plan.json"
    assert sha(probe_path) == plan["toolchain"]["provider_plan_sha256"]
    probe = json.loads(probe_path.read_text())
    original = json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())
    cache = Path(original["private_directory"]) / "c"
    old_private_c = Path(probe["private_directory"]) / "c"
    for name, digest in evaluation["linemarker_input_sha256"].items():
        path = Path(name)
        if not path.is_absolute():
            path = old_private_c / path
        assert sha(path) == digest, "Saved resident input drift: " + name
    assert sha(old_private_c / "resident.i") == evaluation["preprocessed_sha256"]
    for name, digest in {**closure["native_input_seals"], **closure["source_seals"]}.items():
        assert sha(cache / name) == digest, "Cache source drift: " + name
    for row in closure["object_rows"]:
        assert sha(cache / row["path"]) == row["sha256"]
    cc = plan["toolchain"]["compiler"]
    assert sha(Path(cc)) == plan["toolchain"]["compiler_sha256"]
    private = Path(tempfile.mkdtemp(prefix="cascade-v4-helper-",
                                   dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
    c = private / "c"
    for name in {**closure["native_input_seals"], **closure["source_seals"]}:
        dest = c / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cache / name, dest)
    bodies = [r["definition"] for r in authority["original_accessor_definitions"]]
    originals = {n: (c / n).read_text(encoding="utf-8") for n in ("deepseek_v4.c", "Makefile", "Makefile.deepseek-v4")}
    generated = candidate_files(originals["deepseek_v4.c"], originals["Makefile"],
                                originals["Makefile.deepseek-v4"], bodies)
    for name, text in zip(originals, generated):
        (c / name).write_text(text, encoding="utf-8")
    harness = ROOT / "c/tools/cascade/v4_helper_fixture.c"
    shutil.copy2(harness, c / "tests/test_v4_layer_gpu_helpers.c")
    for record in definition_records((c / "deepseek_v4.c").read_text(), NAMES):
        assert record["definition"] == next(r["definition"] for r in authority["original_accessor_definitions"]
                                             if r["symbol"] == record["symbol"])
    diff = "".join("".join(difflib.unified_diff(originals[name].splitlines(True),
                  (c / name).read_text().splitlines(True), fromfile="a/c/" + name, tofile="b/c/" + name))
                  for name in originals)
    (private / "candidate.patch").write_text(diff, encoding="utf-8")
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(probe["environment"])
    env["PATH"] = str(Path(cc).parent) + os.pathsep + str(UTIL) + os.pathsep + env["PATH"]
    report = {"id": plan["id"], "plan_sha256": sha(plan_path),
              "driver_sha256": sha(Path(__file__)), "fixture_sha256": sha(harness),
              "private_directory": str(private), "complete": False, "stages": {"S0-source": True},
              "candidate_patch": diff, "steps": [], "compilations": 0, "links": 0,
              "preprocess_commands": 0, "native_helper_runs": 0, "fake_make_commands": 0,
              "GPU_jobs": 0, "full_regression_retries": 0, "old_negatives_waived": False, "G5": "HOLD"}
    budgets = {"preprocess": 20, "compile": 90, "link": 15, "native": 10, "make": 20, "inspect": 15}
    spent = {k: 0.0 for k in budgets}

    def checkpoint():
        report["wall_s"] = time.monotonic() - start
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def run(command, label, family, cwd=c):
        remaining = min(180 - (time.monotonic() - start), budgets[family] - spent[family])
        assert remaining > 0, "Frozen budget exhausted"
        log = private / (label + ".log")
        assert not log.exists()
        before = time.monotonic()
        proc, timed_out, job = None, False, OwnedJob()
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
        wall = time.monotonic() - before
        spent[family] += wall
        row = {"command": [str(x) for x in command], "label": label, "family": family,
               "exit_code": proc.returncode, "timed_out": timed_out, "owned_job_closed": True,
               "wall_s": wall, "log_sha256": sha(log)}
        report["steps"].append(row)
        checkpoint()
        assert row["exit_code"] == 0 and not timed_out, "HOLD, no retry: " + label
        return log.read_text(encoding="utf-8", errors="replace")

    def flags(unit, output, preprocess=False):
        words = list(probe["original_provider_command"])
        words[words.index("-DCOLI_V4_UNIT_LAYER")] = "-D" + unit
        words[words.index("-o") + 1] = output
        words[words.index("-MF") + 1] = output + ".d"
        if preprocess:
            words[words.index("-c")] = "-E"
        return words

    checkpoint()
    try:
        for unit, output in (("COLI_V4_UNIT_LAYER_RESIDENT", "candidate-resident.i"),
                             ("COLI_V4_UNIT_LAYER_GPU_HELPERS", "candidate-helper.i")):
            report["preprocess_commands"] += 1
            run(flags(unit, output, True), output, "preprocess")
        resident = (c / "candidate-resident.i").read_text()
        baseline = (old_private_c / "resident.i").read_text()
        helper = (c / "candidate-helper.i").read_text()
        assert source_exports(resident) == source_exports(baseline), "Resident ownership drift"
        assert source_exports(helper) == set(NAMES), "Extra helper exports"
        for a, b in zip(definition_records(resident, NAMES), definition_records(baseline, NAMES)):
            assert pp_tokens(a["definition"]) == pp_tokens(b["definition"]), "Accessor token drift"
        report["resident_exports"] = sorted(source_exports(resident))
        report["helper_preprocessed_exports"] = sorted(source_exports(helper))
        report["stages"]["S1-preprocess"] = True
        report["compilations"] += 1
        run(flags("COLI_V4_UNIT_LAYER_GPU_HELPERS", OBJ), "compile-helper", "compile")
        nm = Path(cc).with_name("nm.exe")
        assert sha(nm) == closure["nm"]["sha256"]
        nm_text = run([nm, "-g", "-P", OBJ], "helper-symbols", "inspect")
        definitions, undefined = nm_symbols(nm_text)
        assert {s for s in definitions if s.startswith(("coli_", "g_v4_"))} == set(NAMES)
        assert not {s for s in undefined if s.startswith(("coli_", "g_v4_"))}
        report["helper_nm"] = nm_text
        report["stages"]["S2-symbols"] = True
        reference = ('#include "deepseek_v4_internal.h"\n#include <stdio.h>\n#include <string.h>\n' +
                     "\n\n".join(bodies) + "\n")
        (c / "helper-reference.c").write_text(reference, encoding="utf-8")
        ref_flags = flags("COLI_V4_UNIT_LAYER_GPU_HELPERS", "reference.o")
        ref_flags[ref_flags.index("deepseek_v4.c")] = "helper-reference.c"
        ref_flags[1:1] = ["-Dcoli_v4_layer_gpu=reference_layer_gpu",
                          "-Dcoli_v4_layer_gpu_set=reference_layer_gpu_set"]
        report["compilations"] += 1
        run(ref_flags, "compile-reference", "compile")
        report["stages"]["S3-reference"] = True
        test_flags = flags("COLI_V4_UNIT_LAYER_GPU_HELPERS", "fixture.o")
        test_flags[test_flags.index("deepseek_v4.c")] = "tests/test_v4_layer_gpu_helpers.c"
        test_flags[1:1] = ["-I."]
        report["compilations"] += 1
        run(test_flags, "compile-fixture", "compile")
        report["links"] += 1
        run([cc, OBJ, "reference.o", "fixture.o", "-o", "helper-check.exe",
             "-pthread", "-lm", "-fopenmp", "-static", "-lpsapi"], "link-helper-check", "link")
        report["native_helper_runs"] += 1
        behavior = run([c / "helper-check.exe"], "helper-behavior", "native")
        report["behavior"] = json.loads(behavior)
        assert report["behavior"]["matched"] and report["behavior"]["checks"] > 10000
        report["stages"]["S4-behavior"] = True
        # Stand-in Make checks only; no native build or original failed link.
        fake = private / "fake-make"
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
                "fake-make-" + str(index), "make", fake)
            counts.append(len((fake / "calls.log").read_text().splitlines()))
        assert counts == [1, 1, 2, 3], ("Build/noop/header/flag invalidation", counts)
        for immutable in ("Makefile.deepseek-v4.units", "deepseek_v4.h", "deepseek_v4_internal.h"):
            assert sha(c / immutable) == sha(cache / immutable)
        assert originals["Makefile.deepseek-v4"].split("V4_OBJS =", 1)[1].splitlines()[0] == (
            c / "Makefile.deepseek-v4").read_text().split("V4_OBJS =", 1)[1].splitlines()[0]
        report["fake_make_compile_counts"] = counts
        parent_occurrences = (c / "Makefile").read_text().count("$(V4_LAYER_GPU_TEST_OBJ)")
        assert parent_occurrences == 2, "Helper must occur once in request and once in link list"
        report["parent_helper_request_and_link_occurrences"] = parent_occurrences
        report["stages"]["S5-wiring"] = True
        report["original_objects_unchanged"] = all(sha(cache / r["path"]) == r["sha256"] for r in closure["object_rows"])
        assert report["original_objects_unchanged"]
        report["candidate_file_sha256"] = {n: sha(c / n) for n in (*originals, "tests/test_v4_layer_gpu_helpers.c")}
        report["artifact_sha256"] = {n: sha(c / n) for n in
            (OBJ, OBJ + ".d", "reference.o", "fixture.o", "helper-check.exe", "candidate-resident.i", "candidate-helper.i")}
        report["complete"] = True
        report["decision"] = "SCOPED_HELPER_PASS_PRIVATE_ONLY; nine other missing symbols and all original G5 gaps remain"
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
