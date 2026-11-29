"""One frozen test-infrastructure validation, with hostile ambient OMP settings."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile
from run_regression import ROOT, OUT, OwnedJob


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    target = OUT / "fixture-repair-results.json"
    assert not target.exists(), "No implicit retry/overwrite"
    plan = json.loads((OUT / "fixture-repair-plan.json").read_text())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    raw = subprocess.check_output(["git", "-c", "core.autocrlf=false",
                                   "archive", "--format=zip", commit], cwd=ROOT)
    private = Path(tempfile.mkdtemp(prefix="cascade-fixture-repair-",
                                  dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        archive.extractall(private)
    for name in ("test_cli_output.py", "test_qwen_image_cli.py", "test_setup_flow.py"):
        path = "c/tests/" + name
        assert (private / path).read_bytes() == subprocess.check_output(
            ["git", "show", commit + ":" + path], cwd=ROOT)
    selected = private / "selected.json"
    selected.write_text(json.dumps({"selectors": plan["validation"]["selected"]}))
    receipt = private / "outcomes.json"
    log = private / "test.log"
    cc = json.loads((OUT / "retained-build.json").read_text())["steps"][0]["command"][0]
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CC=cc,
               OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1",
               COLI_CUDA="0", COLI_CUDA_CHAIN="0", USAGE_SAVE="0",
               DORY_CPU_SAMPLE_RADIX="1")
    env["PATH"] = str(Path(cc).parent) + os.pathsep + env["PATH"]
    report = {"experiment": plan["id"], "source_commit": commit,
              "plan_sha256": digest(OUT / "fixture-repair-plan.json"),
              "private_directory": str(private), "complete": False,
              "GPU_model_starts": 0, "G5": "HOLD: targeted fixture repair only",
              "production_changes": False, "old_negatives_waived": False,
              "hostile_environment": {"OMP_NUM_THREADS": "2", "COLI_NO_OMP_TUNE": "1"}}
    target.write_text(json.dumps(report, indent=2) + "\n")
    job = OwnedJob()
    process = None
    start = time.perf_counter()
    try:
        with log.open("wb") as stream:
            process = subprocess.Popen(
                [sys.executable, str(ROOT / "c/tools/cascade/discriminate_regression.py"),
                 "--worker", str(receipt), "--plan", str(selected)],
                cwd=private / "c", env=env, stdout=stream, stderr=subprocess.STDOUT)
            job.assign(process)
            process.wait(timeout=240)
        report["complete"] = True
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        job.close()
        if process:
            process.wait(timeout=10)
            report["exit_code"] = process.returncode
        report["owned_job_closed"] = True
        report["wall_s"] = time.perf_counter() - start
        report["private_log_sha256"] = digest(log)
        if receipt.exists():
            data = json.loads(receipt.read_text())
            report["tests_run"] = data.get("tests_run")
            report["outcomes"] = [
                {"id": r["id"], "status": r["status"],
                 "private_detail_sha256": hashlib.sha256(r["detail"].encode()).hexdigest()}
                for r in data["outcomes"]]
            report["counts"] = {s: sum(r["status"] == s for r in data["outcomes"])
                                for s in ("pass", "skip", "failure", "error", "subtest_failure")}
            report["private_outcomes_sha256"] = digest(receipt)
        target.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: report.get(k) for k in
                          ("complete", "exit_code", "tests_run", "counts", "wall_s", "G5")}, indent=2))


if __name__ == "__main__":
    main()
