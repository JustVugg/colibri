"""Bounded private CPU dependency + existing independent Qwen oracle generation."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.request
import zipfile
from run_regression import ROOT, OUT, OwnedJob


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=OUT / "qwen-fixture-plan.json")
    parser.add_argument("--output", type=Path, default=OUT / "qwen-fixture-build.json")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    destination = args.output
    assert not destination.exists(), "No implicit retry/overwrite"
    repair = json.loads((OUT / "fixture-repair-results.json").read_text())
    assert repair["complete"] and repair["exit_code"] == 0
    assert repair["counts"]["pass"] > 0
    assert all(repair["counts"][s] == 0 for s in ("skip", "failure", "error", "subtest_failure"))
    plan = json.loads(args.plan.read_text())
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    platform_tag = sysconfig.get_platform().replace("-", "_")
    assert f"-{tag}-{tag}-{platform_tag}.whl" in plan["dependencies"]["torch"], "wheel/interpreter ABI mismatch before environment creation"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    prior = None
    if args.resume:
        prior = json.loads(args.resume.read_text(encoding="utf-8"))
        assert plan["resume_prior_receipt"] == args.resume.name
        assert not prior["complete"] and prior["error"]["type"] == "UnicodeDecodeError"
        assert prior["steps"][-1]["name"] == "resolve-binary-dependencies"
        assert prior["steps"][-1]["exit_code"] == 0
        assert not any(s["name"] == "install-private-pinned-wheels" for s in prior["steps"])
        private = Path(prior["private_directory"])
        commit = prior["source_commit"]
    else:
        private = Path(tempfile.mkdtemp(prefix="cascade-qwen-fixture-",
                                      dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
        raw = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", commit], cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            archive.extractall(private / "source")
    c = private / "source/c"
    env_path = private / "venv"
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PIP_CACHE_DIR=str(private / "pip-cache"),
               PIP_DISABLE_PIP_VERSION_CHECK="1", HF_HOME=str(private / "hf-cache"))
    began = time.perf_counter()
    report = {"experiment": plan["id"], "source_commit": commit,
              "plan_sha256": digest(args.plan),
              "python_version": sys.version, "python_tag": tag, "platform_tag": platform_tag,
              "private_directory": str(private), "steps": [], "complete": False,
              "GPU_model_starts": 0, "installed_changes": False, "G5": "HOLD: fixture provisioning only"}
    if prior:
        report["resumed_resolution_sha256"] = digest(private / "resolution.json")
        report["prior_receipt_sha256"] = digest(args.resume)
        report["prior_setup_cost_s"] = prior["wall_s"]

    def checkpoint():
        report["wall_s"] = time.perf_counter() - began
        destination.write_text(json.dumps(report, indent=2) + "\n")

    def run(command, name):
        remaining = 900 - (time.perf_counter() - began)
        if remaining <= 0:
            raise TimeoutError("provisioning budget")
        log = private / (name + ".log")
        job, process = OwnedJob(), None
        start = time.perf_counter()
        try:
            with log.open("wb") as stream:
                process = subprocess.Popen([str(x) for x in command], cwd=c, env=env,
                                           stdout=stream, stderr=subprocess.STDOUT)
                job.assign(process)
                process.wait(timeout=min(360, remaining))
        finally:
            job.close()
            if process:
                process.wait(timeout=10)
            row = {"name": name, "command": [str(x) for x in command],
                   "exit_code": process.returncode if process else None,
                   "wall_s": time.perf_counter() - start,
                   "private_log": log.name, "log_sha256": digest(log), "owned_job_closed": True}
            report["steps"].append(row)
            checkpoint()
            print(json.dumps(row), flush=True)
        if process.returncode:
            raise RuntimeError(name + " failed; preserve log, no automatic retry")

    checkpoint()
    try:
        if not prior:
            run([sys.executable, "-m", "venv", env_path], "create-private-venv")
        python = env_path / "Scripts/python.exe"
        requirements = [
            "torch @ " + plan["dependencies"]["torch"],
            "transformers==" + plan["dependencies"]["transformers"],
            "safetensors==" + plan["dependencies"]["safetensors"],
            "numpy==" + plan["dependencies"]["numpy"]
        ]
        resolution = private / "resolution.json"
        if not prior:
            run([python, "-m", "pip", "install", "--dry-run", "--ignore-installed",
                 "--only-binary=:all:", "--no-input", "--index-url", "https://pypi.org/simple",
                 "--report", resolution, *requirements], "resolve-binary-dependencies")
        installs = json.loads(resolution.read_text(encoding="utf-8"))["install"]
        packages = []
        for package in installs:
            remaining = 900 - (time.perf_counter() - began)
            if remaining <= 0:
                raise TimeoutError("dependency HEAD budget")
            info = package["download_info"]
            url = info["url"]
            assert url.endswith(".whl"), "No source builds"
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=min(30, remaining)) as response:
                size = int(response.headers["Content-Length"])
            packages.append({"name": package["metadata"]["name"],
                             "version": package["metadata"]["version"],
                             "url": url, "sha256": info["archive_info"]["hashes"]["sha256"], "bytes": size})
        total = sum(p["bytes"] for p in packages)
        assert total <= plan["budget"]["maximum_resolved_wheel_bytes"], "dependency cost gate"
        report["resolved_packages"] = packages
        report["resolved_wheel_bytes"] = total
        lock = private / "requirements.lock"
        lock.write_text("\n".join(p["url"] + "#sha256=" + p["sha256"] for p in packages) + "\n")
        report["lock_sha256"] = digest(lock)
        checkpoint()
        run([python, "-m", "pip", "install", "--no-deps", "--only-binary=:all:",
             "--no-input", "-r", lock], "install-private-pinned-wheels")
        installed = sum(p.stat().st_size for p in env_path.rglob("*") if p.is_file())
        report["private_environment_bytes"] = installed
        assert installed <= plan["budget"]["maximum_private_environment_bytes"]
        run([python, "-m", "pip", "check"], "dependency-consistency")
        fixture_source = c / "qwen36_tiny_v128"
        fixture = c / "qwen36_tiny_v128_c"
        run([python, c / "tools/make_qwen36_tiny.py", "--out", fixture_source,
             "--ref-mode", "full", "--vocab", "128", "--seed", "20260817",
             "--emit-ref", fixture_source / "ref_full.json"], "generate-independent-full-reference")
        run([python, c / "tools/convert_qwen36.py", "--model", fixture_source,
             "--out", fixture, "--ebits", "8"], "convert-existing-fixture")
        reference = json.loads((fixture_source / "ref_full.json").read_text())
        assert "tf_pred" in reference and "full_ids" in reference
        assert (fixture / "model-globals.safetensors").is_file()
        report["fixture_files"] = {
            str(p.relative_to(c)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": digest(p)}
            for directory in (fixture_source, fixture) for p in directory.rglob("*") if p.is_file()}
        report["reference_positions"] = len(reference["tf_pred"])
        report["complete"] = True
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({k: report.get(k) for k in
                          ("complete", "resolved_wheel_bytes", "private_environment_bytes",
                           "reference_positions", "wall_s", "error", "G5")}), flush=True)


if __name__ == "__main__":
    main()
