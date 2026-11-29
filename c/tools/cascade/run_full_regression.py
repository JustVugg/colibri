"""Fresh canonical full configured Make/Python CPU block with explicit skip ledger."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from run_regression import ROOT, OUT, OwnedJob

TEMP = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp/opencode"
UTIL = TEMP / "dory-tools/w64devkit/bin"
MAKE = UTIL / "mingw32-make.exe"
SHELL = UTIL / "sh.exe"
APPENDED = """\
.PHONY: cascade-inventory cascade-build cascade-python-deps
cascade-inventory:
\t$(file >cascade-test-bins.txt,$(TEST_BINS))
\t$(file >cascade-flags.txt,CC=$(CC)|TRIPLET=$(TRIPLET)|CFLAGS=$(CFLAGS)|LDFLAGS=$(LDFLAGS)|TEST_EXCLUDE=$(TEST_EXCLUDE))
\t@echo inventory-ready
cascade-build: $(TEST_BINS)
cascade-python-deps: $(RANSLIB) tests/test_ggml_quants$(EXE) tests/test_gguf_c$(EXE) tests/test_gq_dot$(EXE) tests/test_qwen36_gguf_hostdrop$(EXE) tests/test_qwen36_sample_radix$(EXE)
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify_skip(reason):
    text = reason.lower()
    if "resumes only from the end" in text:
        return "known_capability_not_passed"
    if any(x in text for x in ("torch", "numpy", "transformers", "safetensors", "tokenizers", "jinja", "not installed")):
        return "dependency_unavailable"
    if any(x in text for x in ("fixture", "checkpoint", "container", "model is absent", "model not")):
        return "fixture_or_model_unavailable"
    if any(x in text for x in ("not built", "binary", "executable", "build ")):
        return "binary_unavailable"
    if any(x in text for x in ("windows", "linux", "darwin", "vulkan", "cuda", "metal", "platform", "posix", "win32")):
        return "platform_or_backend_scope"
    return "unresolved_skip"


def setup(plan):
    generated = json.loads((OUT / "qwen-fixture-build-v3.json").read_text())
    host = json.loads((OUT / "qwen-mandatory-results.json").read_text())
    assert generated["complete"]
    cc = Path(json.loads((OUT / "retained-build.json").read_text())["steps"][0]["command"][0])
    assert MAKE.is_file() and SHELL.is_file() and cc.is_file()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    private = Path(tempfile.mkdtemp(prefix="cascade-full-regression-", dir=TEMP))
    raw = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", commit], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        archive.extractall(private)
    c = private / "c"
    source = Path(host["private_directory"]) / "c"
    for name in ("qwen36.c", "qwen36_tier.c", "qwen36_sample.h"):
        assert (source / name).read_bytes() == (c / name).read_bytes(), name + " changed since pinned CPU host"
    assert digest(source / "qwen36.exe") == host["host_sha256"]
    shutil.copy2(source / "qwen36.exe", c / "qwen36.exe")
    fixtures = Path(generated["private_directory"]) / "source/c"
    for name in ("qwen36_tiny_v128", "qwen36_tiny_v128_c"):
        shutil.copytree(fixtures / name, c / name, dirs_exist_ok=True)
    for name, item in generated["fixture_files"].items():
        assert digest(c / name) == item["sha256"], name
    shutil.copy2(source / "qwen36_tiny_v128_c/tokenizer.json", c / "qwen36_tiny_v128_c/tokenizer.json")
    (c / "cascade-inventory.mk").write_text(APPENDED, encoding="utf-8")
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CC=str(cc),
               OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1", COLI_CUDA="0",
               COLI_CUDA_CHAIN="0", DORY_CPU_SAMPLE_RADIX="1", USAGE_SAVE="0",
               QWEN36_TINY_REQUIRED="1", QWEN36_RADIX_REQUIRED="1",
               QWEN36_ENGINE=str(c / "qwen36.exe"), QWEN36_TINY=str(c / "qwen36_tiny_v128_c"),
               QWEN36_TINY_REF=str(c / "qwen36_tiny_v128/ref_full.json"))
    env["PATH"] = str(cc.parent) + os.pathsep + str(UTIL) + os.pathsep + env["PATH"]
    make = [str(MAKE), "-f", "Makefile", "-f", "cascade-inventory.mk",
            "CC=" + str(cc).replace("\\", "/"), "PYTHON=" + sys.executable.replace("\\", "/"),
            "SHELL=" + str(SHELL).replace("\\", "/"), "ARCH=x86-64-v3", "LTO=0",
            "EXTRA_CFLAGS=-D_FILE_OFFSET_BITS=64 -fno-fast-math -ffp-contract=off"]
    if plan.get("Make_OS"):
        assert os.name == "nt" and plan["Make_OS"] == "Windows_NT"
        make.append("OS=Windows_NT")
    return private, c, env, make, commit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--plan", type=Path, default=OUT / "full-regression-plan.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--admission", type=Path, default=OUT / "full-regression-preflight.json")
    args = parser.parse_args()
    target = args.output or OUT / ("full-regression-preflight.json" if args.preflight else "full-regression-results.json")
    assert not target.exists(), "No implicit retry or overwrite"
    if not args.preflight:
        admission = json.loads(args.admission.read_text())
        assert admission["complete"], "Make preflight required before compilation"
    plan_path = args.plan
    plan = json.loads(plan_path.read_text())
    if plan.get("extends"):
        parent = json.loads((OUT / plan["extends"]).read_text())
        plan = dict(parent, **plan)
    private, c, env, make, commit = setup(plan)
    began = time.perf_counter()
    report = {"experiment": plan["id"], "preflight": args.preflight,
              "source_commit": commit, "plan_sha256": digest(plan_path),
              "private_directory": str(private), "make_command": make,
              "steps": [], "C_tests": [], "complete": False,
              "GPU_jobs": 0, "installed_changes": False, "promoted": False,
              "G5": "HOLD: configured regression scope does not include actual-recipient HTTP/tools/cancel/artifact rollback"}

    def checkpoint():
        report["wall_s"] = time.perf_counter() - began
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def run(command, name, timeout):
        remaining = 2100 - (time.perf_counter() - began)
        if remaining <= 0:
            raise TimeoutError("full configured wall budget")
        log = private / (name + ".log")
        job, proc = OwnedJob(), None
        start = time.perf_counter()
        timed_out = False
        try:
            with log.open("wb") as stream:
                proc = subprocess.Popen([str(x) for x in command], cwd=c, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT)
                job.assign(proc)
                try:
                    proc.wait(timeout=min(timeout, remaining))
                except subprocess.TimeoutExpired:
                    timed_out = True
        finally:
            job.close()
            if proc:
                proc.wait(timeout=10)
            row = {"name": name, "exit_code": proc.returncode if proc else None,
                   "timed_out": timed_out, "wall_s": time.perf_counter() - start,
                   "private_log": log.name, "log_sha256": digest(log), "owned_job_closed": True}
            report["steps"].append(row)
            checkpoint()
        print(json.dumps(row), flush=True)
        return row

    checkpoint()
    try:
        inventory = run([*make, "cascade-inventory"], "Make-inventory", 30)
        assert inventory["exit_code"] == 0 and not inventory["timed_out"], "Make inventory failed before compile"
        bins = (c / "cascade-test-bins.txt").read_text().split()
        assert bins and "tests/test_qwen36_sample_radix.exe" in bins
        report["C_inventory"] = bins
        report["Make_expanded_configuration"] = (c / "cascade-flags.txt").read_text()
        assert "x86_64-w64-mingw32" in report["Make_expanded_configuration"]
        if args.preflight:
            dry = run([*make, "-n", "cascade-build", "cascade-python-deps"], "Make-dry-run", 60)
            assert dry["exit_code"] == 0 and not dry["timed_out"], "Dry-run dependency graph failed"
            report["complete"] = True
        else:
            build = run([*make, "-j4", "cascade-build"], "build-full-C", 600)
            report["C_build_complete"] = build["exit_code"] == 0 and not build["timed_out"]
            if report["C_build_complete"]:
                start = time.perf_counter()
                for index, binary in enumerate(bins):
                    if time.perf_counter() - start >= 300:
                        report["C_execution_budget_exceeded"] = True
                        break
                    result = run([c / binary], f"C-{index:04d}", min(60, 300-(time.perf_counter()-start)))
                    text = (private / result["private_log"]).read_text(encoding="utf-8", errors="replace")
                    skips = [s for s in text.splitlines() if re.search(r"\bskip(?:ped)?\b", s, re.I)]
                    status = ("failed" if result["exit_code"] != 0 or result["timed_out"] else
                              "zero_exit_with_skip_text_not_full_pass_credit" if skips else "pass")
                    report["C_tests"].append({"binary": binary, **result, "status": status,
                                              "skip_text": skips[:20]})
                report["C_execution_complete"] = len(report["C_tests"]) == len(bins)
            deps = run([*make, "-j4", "cascade-python-deps"], "build-Python-native-prerequisites", 180)
            report["python_native_prerequisites_complete"] = deps["exit_code"] == 0 and not deps["timed_out"]
            report["host_sha256_after_Make"] = digest(c / "qwen36.exe")
            receipt = private / "python-outcomes.json"
            result = run([sys.executable, "-X", "utf8", c / "tools/cascade/run_regression.py",
                          "--discover", receipt], "full-Python-discovery", 900)
            if receipt.exists():
                data = json.loads(receipt.read_text(encoding="utf-8"))
                outcomes = data["outcomes"]
                report["python_tests_run"] = data.get("tests_run")
                report["python_counts"] = {s: sum(r["status"] == s for r in outcomes) for s in
                                          ("pass", "skip", "failure", "error", "subtest_failure",
                                           "expected_failure", "unexpected_success")}
                report["python_outcomes"] = [
                    {"id": r["id"], "status": r["status"],
                     "private_detail_sha256": hashlib.sha256(r["detail"].encode()).hexdigest(),
                     **({"skip_classification": classify_skip(r["detail"]),
                         "skip_reason": r["detail"]} if r["status"] == "skip" else {})} for r in outcomes]
                required = json.loads((OUT / "qwen-enabled-results.json").read_text())["outcomes"]
                passed = {r["id"].replace("tests.", "") for r in outcomes if r["status"] == "pass"}
                report["mandatory_methods_not_passed"] = [
                    r["id"] for r in required if r["id"].replace("tests.", "") not in passed]
                report["private_python_outcomes_sha256"] = digest(receipt)
            report["python_discovery_complete"] = not result["timed_out"] and report.get("python_tests_run") is not None
            report["complete"] = bool(report.get("C_execution_complete") and
                                      report["python_native_prerequisites_complete"] and report["python_discovery_complete"])
            report["configured_successful"] = bool(report["complete"] and
                all(s["exit_code"] == 0 and not s["timed_out"] for s in report["steps"]) and
                not report.get("mandatory_methods_not_passed"))
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({k: report.get(k) for k in
                          ("complete", "configured_successful", "C_build_complete",
                           "python_tests_run", "python_counts", "mandatory_methods_not_passed",
                           "wall_s", "error", "G5")}), flush=True)


if __name__ == "__main__":
    main()
