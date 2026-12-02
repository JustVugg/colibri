"""Mandatory generated-Qwen CPU/native/API checks, with no missing-fixture skips."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from prepare_retained import normalize_header
from run_regression import ROOT, OUT, OwnedJob


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    destination = OUT / "qwen-mandatory-results.json"
    assert not destination.exists(), "No implicit retry/overwrite"
    plan_path = OUT / "qwen-mandatory-plan.json"
    plan = json.loads(plan_path.read_text())
    generated = json.loads((OUT / "qwen-fixture-build-v3.json").read_text())
    assert generated["complete"], "No mandatory coverage without independently generated fixtures"
    build = json.loads((OUT / "retained-build.json").read_text())
    retained = json.loads((OUT / "retained-plan.json").read_text())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    private = Path(tempfile.mkdtemp(prefix="cascade-qwen-mandatory-",
                                  dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
    raw = subprocess.check_output(["git", "-c", "core.autocrlf=false",
                                   "archive", "--format=zip", commit], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        archive.extractall(private)
    c = private / "c"
    normalized = normalize_header((c / "qwen36_sample.h").read_text())
    assert hashlib.sha256(normalized.encode()).hexdigest() == retained["source_identity"]["normalized_header_sha256"]
    original = Path(generated["private_directory"]) / "source/c"
    for name in ("qwen36_tiny_v128", "qwen36_tiny_v128_c"):
        shutil.copytree(original / name, c / name)
    for name, item in generated["fixture_files"].items():
        assert digest(c / name) == item["sha256"], "generated fixture identity"
    sys.path.insert(0, str(c / "tests"))
    from prefix_serve_harness import ensure_byte_tokenizer
    fixture = c / "qwen36_tiny_v128_c"
    ensure_byte_tokenizer(fixture, size=128)
    tokenizer_sha = digest(fixture / "tokenizer.json")
    exe = c / "qwen36.exe"
    cc = build["steps"][0]["command"][0]
    flags = [f for f in build["flags"] if f != "-DCOLI_CUDA"]
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CC=cc,
               OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1",
               COLI_CUDA="0", COLI_CUDA_CHAIN="0", COLI_VULKAN="0", COLI_VK_CHAIN="0",
               USAGE_SAVE="0", COLI_DENSE_I8="0", QWEN36_TINY_REQUIRED="1",
               QWEN36_ENGINE=str(exe), QWEN36_TINY=str(fixture),
               QWEN36_TINY_REF=str(c / "qwen36_tiny_v128/ref_full.json"))
    env["PATH"] = str(Path(cc).parent) + os.pathsep + env["PATH"]
    copied_plan = private / "selected.json"
    copied_plan.write_bytes(plan_path.read_bytes())
    report = {"experiment": plan["id"], "source_commit": commit,
              "plan_sha256": digest(plan_path), "private_directory": str(private),
              "fixture_receipt_sha256": digest(OUT / "qwen-fixture-build-v3.json"),
              "fixture_tokenizer_sha256": tokenizer_sha,
              "sampler_normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
              "flags": flags, "steps": [], "arms": [], "complete": False,
              "GPU_jobs": 0, "installed_changes": False, "promoted": False,
              "G5": "HOLD: mandatory generated-Qwen block, not full configured suite/actual-model API/tools"}
    began = time.perf_counter()

    def checkpoint():
        report["wall_s"] = time.perf_counter() - began
        destination.write_text(json.dumps(report, indent=2) + "\n")

    def run(command, name, timeout, child_env):
        remaining = 900 - (time.perf_counter() - began)
        if remaining <= 0:
            raise TimeoutError("mandatory block budget")
        log = private / (name + ".log")
        job, process = OwnedJob(), None
        start = time.perf_counter()
        try:
            with log.open("wb") as stream:
                process = subprocess.Popen([str(x) for x in command], cwd=c, env=child_env,
                                           stdout=stream, stderr=subprocess.STDOUT)
                job.assign(process)
                process.wait(timeout=min(timeout, remaining))
        finally:
            job.close()
            if process:
                process.wait(timeout=10)
            result = {"name": name, "exit_code": process.returncode if process else None,
                      "wall_s": time.perf_counter() - start, "private_log": log.name,
                      "log_sha256": digest(log), "owned_job_closed": True}
            report["steps"].append(result)
            checkpoint()
            print(json.dumps(result), flush=True)
        return result

    checkpoint()
    try:
        result = run([cc, *flags, c / "qwen36.c", c / "qwen36_tier.c",
                      "-o", exe, *build["link_flags"]], "build-retained-CPU-host", 180, env)
        assert result["exit_code"] == 0, "host build failure, no retry"
        report["host_sha256"] = digest(exe)
        for selector in plan["arms"]:
            arm_env = dict(env)
            if selector is not None:
                arm_env["DORY_CPU_SAMPLE_RADIX"] = selector
            receipt = private / f"outcomes-{selector}.json"
            result = run([sys.executable, ROOT / "c/tools/cascade/discriminate_regression.py",
                          "--worker", receipt, "--plan", copied_plan],
                         "mandatory-" + str(selector), 360, arm_env)
            arm = {"selector": selector}
            report["arms"].append(arm)
            if receipt.exists():
                data = json.loads(receipt.read_text(encoding="utf-8"))
                arm["tests_run"] = data.get("tests_run")
                arm["outcomes"] = [
                    {"id": r["id"], "status": r["status"],
                     "private_detail_sha256": hashlib.sha256(r["detail"].encode()).hexdigest()}
                    for r in data["outcomes"]]
                arm["counts"] = {s: sum(r["status"] == s for r in data["outcomes"])
                                 for s in ("pass", "skip", "failure", "error", "subtest_failure")}
                arm["private_outcomes_sha256"] = digest(receipt)
            checkpoint()
            assert result["exit_code"] == 0, "mandatory arm failed, no retry"
            assert arm["counts"]["pass"] > 0 and all(
                arm["counts"][s] == 0 for s in ("skip", "failure", "error", "subtest_failure")), "No missing-fixture/skipped gate credit"
        report["complete"] = True
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({k: report.get(k) for k in
                          ("complete", "error", "wall_s", "host_sha256", "G5")}), flush=True)


if __name__ == "__main__":
    main()
