"""One enabled continuation for the exact frozen executed-method list."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from run_regression import ROOT, OUT, OwnedJob


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    target = OUT / "qwen-enabled-results.json"
    assert not target.exists(), "No implicit retry"
    plan_path = OUT / "qwen-enabled-plan.json"
    plan = json.loads(plan_path.read_text())
    prior_path = OUT / "qwen-mandatory-results.json"
    prior = json.loads(prior_path.read_text())
    assert not prior["complete"] and len(prior["arms"]) == 1
    default = prior["arms"][0]
    assert default["selector"] is None
    assert default["counts"] == {"pass": 78, "skip": 1, "failure": 0, "error": 0, "subtest_failure": 0}
    skipped = [r["id"] for r in default["outcomes"] if r["status"] == "skip"]
    assert skipped == [plan["capability_ledger"]["id"]]
    names = sorted(r["id"] for r in default["outcomes"] if r["status"] == "pass")
    assert len(names) == plan["expected_methods"]
    assert hashlib.sha256(json.dumps(names).encode()).hexdigest() == plan["sorted_method_list_sha256"]
    private = Path(prior["private_directory"])
    c = private / "c"
    exe = c / "qwen36.exe"
    assert digest(exe) == prior["host_sha256"]
    identities = {}
    base = "ab98f29f8acef3a48dc37838c3d896c9acc9b908"
    for name in ("prefix_serve_harness.py", "test_qwen36_prefix_serve.py"):
        path = "c/tests/" + name
        blob = subprocess.check_output(["git", "show", base + ":" + path], cwd=ROOT)
        assert (private / path).read_bytes() == blob, "capability source identity"
        identities[path] = digest(private / path)
    generated = json.loads((OUT / "qwen-fixture-build-v3.json").read_text())
    assert generated["complete"]
    for name, item in generated["fixture_files"].items():
        assert digest(c / name) == item["sha256"]
    fixture = c / "qwen36_tiny_v128_c"
    assert digest(fixture / "tokenizer.json") == prior["fixture_tokenizer_sha256"]
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    cc = json.loads((OUT / "retained-build.json").read_text())["steps"][0]["command"][0]
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CC=cc,
               OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1", COLI_DENSE_I8="0",
               COLI_CUDA="0", COLI_CUDA_CHAIN="0", COLI_VULKAN="0", COLI_VK_CHAIN="0",
               USAGE_SAVE="0", QWEN36_TINY_REQUIRED="1", QWEN36_ENGINE=str(exe),
               QWEN36_TINY=str(fixture), QWEN36_TINY_REF=str(c / "qwen36_tiny_v128/ref_full.json"),
               DORY_CPU_SAMPLE_RADIX="1")
    env["PATH"] = str(Path(cc).parent) + os.pathsep + env["PATH"]
    selected = private / "enabled-selected.json"
    selected.write_text(json.dumps({"selectors": names}))
    receipt, log = private / "enabled-outcomes.json", private / "enabled.log"
    report = {"experiment": plan["id"], "source_commit": prior["source_commit"],
              "plan_sha256": digest(plan_path), "prior_receipt_sha256": digest(prior_path),
              "host_sha256": digest(exe), "capability_sources": identities,
              "excluded_capability": plan["capability_ledger"], "selector": "1",
              "complete": False, "GPU_jobs": 0, "installed_changes": False, "promoted": False,
              "G5": plan["G5"], "private_directory": str(private)}
    target.write_text(json.dumps(report, indent=2) + "\n")
    job, proc = OwnedJob(), None
    start = time.perf_counter()
    try:
        with log.open("wb") as stream:
            proc = subprocess.Popen(
                [sys.executable, "-X", "utf8", str(ROOT / "c/tools/cascade/discriminate_regression.py"),
                 "--worker", str(receipt), "--plan", str(selected)],
                cwd=c, env=env, stdout=stream, stderr=subprocess.STDOUT)
            job.assign(proc)
            proc.wait(timeout=360)
        assert proc.returncode == 0, "enabled methods failed"
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        job.close()
        if proc:
            proc.wait(timeout=10)
        report["owned_job_closed"] = True
        report["exit_code"] = proc.returncode if proc else None
        report["wall_s"] = time.perf_counter() - start
        report["private_log_sha256"] = digest(log)
        if receipt.exists():
            data = json.loads(receipt.read_text(encoding="utf-8"))
            report["tests_run"] = data.get("tests_run")
            report["outcomes"] = [
                {"id": r["id"], "status": r["status"],
                 "private_detail_sha256": hashlib.sha256(r["detail"].encode()).hexdigest()}
                for r in data["outcomes"]]
            report["counts"] = {s: sum(r["status"] == s for r in data["outcomes"])
                                for s in ("pass", "skip", "failure", "error", "subtest_failure")}
            report["private_outcomes_sha256"] = digest(receipt)
            expected = {"pass": 78, "skip": 0, "failure": 0, "error": 0, "subtest_failure": 0}
            report["complete"] = (report["exit_code"] == 0 and report["tests_run"] == 78
                                  and report["counts"] == expected
                                  and sorted(r["id"] for r in report["outcomes"]) == names)
            if not report["complete"]:
                report.setdefault("error", {"type": "GateMismatch", "message": "78 exact methods must pass without skips"})
        target.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: report.get(k) for k in
                          ("complete", "exit_code", "tests_run", "counts", "wall_s", "error", "G5")}), flush=True)


if __name__ == "__main__":
    main()
