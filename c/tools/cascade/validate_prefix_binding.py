"""Nine fixture-routing/native checks without rebuilding or regenerating fixtures."""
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
from run_regression import ROOT, OUT, OwnedJob


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    target = OUT / "prefix-fixture-binding-results.json"
    assert not target.exists()
    plan_path = OUT / "prefix-fixture-binding-plan.json"
    plan = json.loads(plan_path.read_text())
    proof = json.loads((OUT / "targeted-discrimination-results.json").read_text())
    old = json.loads((OUT / "qwen-fixture-build-v3.json").read_text())
    assert proof["complete"] and proof["prefix_tests_run"] == 6
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    private = Path(tempfile.mkdtemp(prefix="cascade-prefix-binding-",
                                  dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
    raw = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", commit], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        archive.extractall(private)
    c = private / "c"
    source = Path(proof["private_directory"]) / "c"
    for name in ("qwen36.c", "qwen36_tier.c", "qwen36_sample.h"):
        assert (c / name).read_bytes() == (source / name).read_bytes()
    assert digest(source / "qwen36.exe") == proof["host_sha256"]
    shutil.copy2(source / "qwen36.exe", c / "qwen36.exe")
    shutil.copytree(source / "qwen36_tiny_v320_c", c / "qwen36_tiny_v320_c")
    for name, item in proof["fixture_files"].items():
        if name.startswith("qwen36_tiny_v320_c/"):
            assert digest(c / name) == item["sha256"]
    original128 = Path(old["private_directory"]) / "source/c"
    selected = private / "selected.json"
    selected.write_text(json.dumps({"selectors": ["tests.test_qwen36_prefix_store"]}))
    receipt, log = private / "outcomes.json", private / "test.log"
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2",
               COLI_NO_OMP_TUNE="1", COLI_CUDA="0", COLI_CUDA_CHAIN="0",
               USAGE_SAVE="0", DORY_CPU_SAMPLE_RADIX="1",
               QWEN36_TINY=str(original128 / "qwen36_tiny_v128_c"),
               QWEN36_PREFIX_STORE_TINY=str(c / "qwen36_tiny_v320_c"))
    result = {"experiment": plan["id"], "source_commit": commit,
              "plan_sha256": digest(plan_path), "private_directory": str(private),
              "host_sha256": proof["host_sha256"], "complete": False,
              "global_fixture": "original128", "dedicated_fixture": "separately pinned320",
              "GPU_jobs": 0, "old_negatives_waived": False, "G5": plan["G5"]}
    job, process = OwnedJob(), None
    start = time.perf_counter()
    try:
        with log.open("wb") as stream:
            process = subprocess.Popen(
                [sys.executable, "-X", "utf8", ROOT / "c/tools/cascade/discriminate_regression.py",
                 "--worker", receipt, "--plan", selected], cwd=c, env=env,
                stdout=stream, stderr=subprocess.STDOUT)
            job.assign(process)
            process.wait(timeout=60)
        assert process.returncode == 0
        data = json.loads(receipt.read_text(encoding="utf-8"))
        result["tests_run"] = data["tests_run"]
        result["outcomes"] = [{"id": r["id"], "status": r["status"],
                               "private_detail_sha256": hashlib.sha256(r["detail"].encode()).hexdigest()}
                              for r in data["outcomes"]]
        assert data["tests_run"] == 9 and len(data["outcomes"]) == 9
        assert all(r["status"] == "pass" for r in data["outcomes"])
        for name, item in old["fixture_files"].items():
            if name.startswith("qwen36_tiny_v128_c/"):
                assert digest(original128 / name) == item["sha256"]
        result["original128_preserved"] = True
        result["complete"] = True
    except BaseException as exc:
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        job.close()
        if process:
            process.wait(timeout=10)
        result.update(owned_job_closed=True, exit_code=process.returncode if process else None,
                      wall_s=time.perf_counter() - start, private_log_sha256=digest(log))
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: result.get(k) for k in
                          ("complete", "tests_run", "original128_preserved", "error", "wall_s", "G5")}))


if __name__ == "__main__":
    main()
