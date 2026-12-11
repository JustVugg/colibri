"""Bounded prefix320 provision + existing Make/Vulkan helper diagnostics."""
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
from run_full_regression import UTIL, SHELL
from run_regression import ROOT, OUT, OwnedJob

BASE = "ab98f29f8acef3a48dc37838c3d896c9acc9b908"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe(receipt):
    """Runs only existing helper operations, not their all-target test classes."""
    sys.path.insert(0, str(Path.cwd()))
    from tests import test_makefile_deps as deps
    from tests import test_makefile_vk_obj as vk
    result = {"environment": {key: os.environ.get(key) for key in ("OS", "SHELL", "CC")},
              "make": deps.MAKE}
    values = deps._make_vars("EXE", "AUTODEP_BINS")
    exe = (values.get("EXE") or [""])[0]
    target = "tests/test_olmoe_segment_real" + exe
    commands = deps._commands([target])
    result.update(exe=exe, generated_bin_count=len(values["AUTODEP_BINS"]),
                  olmoe_target=target, olmoe_command_keys=list(commands),
                  olmoe_target_found=target in commands,
                  olmoe_command=commands.get(target))
    dry = vk._make("-Bn", "VK=1", "colibri" + exe)
    result["Vulkan_dry_exit"] = dry.returncode
    result["Vulkan_dry_stderr"] = dry.stderr[-2500:]
    folded = re.sub(r"\\\r?\n[ \t]*", " ", dry.stdout)
    lines = [line.split() for line in folded.splitlines()]
    words = next((w for w in lines if "-o" in w and w.index("-o") + 1 < len(w)
                  and w[w.index("-o") + 1] == "colibri" + exe and "colibri.c" in w), None)
    result["Vulkan_colibri_command"] = words
    captured = []
    if words:
        original = subprocess.run

        def observe(*args, **kwargs):
            done = original(*args, **kwargs)
            if "-E" in args[0]:
                captured.append({"command": args[0], "exit_code": done.returncode,
                                 "stderr": done.stderr[-4500:]})
            return done

        try:
            vk.subprocess.run = observe
            result["Vulkan_unresolved_symbols"] = sorted(vk._unresolved(words, vk._backend_api()) or [])
        finally:
            vk.subprocess.run = original
    result["preprocessor_calls"] = captured
    result["preprocessing_succeeded"] = bool(captured and all(x["exit_code"] == 0 for x in captured))
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def rule(text):
    lines = text.splitlines()
    start = next(i for i, s in enumerate(lines) if s.startswith("tests/test_olmoe_segment_real$(EXE):"))
    end = next((i for i in range(start + 1, len(lines)) if not lines[i].strip()), len(lines))
    return "\n".join(lines[start:end])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path)
    args = parser.parse_args()
    if args.probe:
        probe(args.probe)
        return
    target = OUT / "targeted-discrimination-results.json"
    assert not target.exists(), "No implicit retry/overwrite"
    plan_path = OUT / "targeted-discrimination-plan.json"
    plan = json.loads(plan_path.read_text())
    generated = json.loads((OUT / "qwen-fixture-build-v3.json").read_text())
    host = json.loads((OUT / "qwen-mandatory-results.json").read_text())
    assert generated["complete"]
    tools = Path(generated["private_directory"])
    python = tools / "venv/Scripts/python.exe"
    assert digest(tools / "requirements.lock") == generated["lock_sha256"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    private = Path(tempfile.mkdtemp(prefix="cascade-targeted-",
                                  dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
    raw = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", commit], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        archive.extractall(private)
    c = private / "c"
    pinned = Path(host["private_directory"]) / "c"
    for name in ("qwen36.c", "qwen36_tier.c", "qwen36_sample.h"):
        assert (c / name).read_bytes() == (pinned / name).read_bytes()
    assert digest(pinned / "qwen36.exe") == host["host_sha256"]
    shutil.copy2(pinned / "qwen36.exe", c / "qwen36.exe")
    for name in ("make_qwen36_tiny.py", "convert_qwen36.py"):
        blob = subprocess.check_output(["git", "show", generated["source_commit"] + ":c/tools/" + name], cwd=ROOT)
        assert (c / "tools" / name).read_bytes() == blob, "generator identity"
    controls = []
    for path in ("c/tests/test_qwen36_prefix_store.py", "c/tests/test_makefile_deps.py",
                 "c/tests/test_makefile_vk_obj.py", "c/colibri.c"):
        blob = subprocess.check_output(["git", "show", BASE + ":" + path], cwd=ROOT)
        controls.append({"path": path, "byte_identical_to_base": (private / path).read_bytes() == blob,
                         "current_sha256": digest(private / path), "base_sha256": hashlib.sha256(blob).hexdigest()})
    base_make = subprocess.check_output(["git", "show", BASE + ":c/Makefile"], cwd=ROOT).decode()
    same_rule = rule((c / "Makefile").read_text()) == rule(base_make)
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    cc = json.loads((OUT / "retained-build.json").read_text())["steps"][0]["command"][0]
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CC=cc, OMP_NUM_THREADS="2",
               COLI_NO_OMP_TUNE="1", COLI_CUDA="0", COLI_CUDA_CHAIN="0",
               USAGE_SAVE="0", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env["PATH"] = str(Path(cc).parent) + os.pathsep + str(UTIL) + os.pathsep + env["PATH"]
    report = {"experiment": plan["id"], "source_commit": commit,
              "plan_sha256": digest(plan_path), "private_directory": str(private),
              "host_sha256": host["host_sha256"], "source_controls": controls,
              "OLMOE_rule_identical_to_base": same_rule, "steps": [], "probes": [],
              "complete": False, "GPU_jobs": 0, "old_negatives_waived": False,
              "G5": "HOLD: targeted discrimination only"}
    began = time.perf_counter()

    def checkpoint():
        report["wall_s"] = time.perf_counter() - began
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def run(command, name, limit, child_env):
        remaining = 180 - (time.perf_counter() - began)
        if remaining <= 0:
            raise TimeoutError("targeted budget")
        log = private / (name + ".log")
        job, process = OwnedJob(), None
        try:
            with log.open("wb") as stream:
                process = subprocess.Popen([str(x) for x in command], cwd=c, env=child_env,
                                           stdout=stream, stderr=subprocess.STDOUT)
                job.assign(process)
                process.wait(timeout=min(limit, remaining))
        finally:
            job.close()
            if process:
                process.wait(timeout=10)
            row = {"name": name, "exit_code": process.returncode if process else None,
                   "private_log": log.name, "log_sha256": digest(log), "owned_job_closed": True}
            report["steps"].append(row)
            checkpoint()
            print(json.dumps(row), flush=True)
        assert row["exit_code"] == 0, name + " failed, no retry"

    checkpoint()
    try:
        for condition in ("sanitized", "explicit-native"):
            child_env = dict(env)
            if condition == "explicit-native":
                child_env.update(OS="Windows_NT", SHELL=str(SHELL).replace("\\", "/"))
            receipt = private / (condition + ".json")
            run([sys.executable, "-X", "utf8", ROOT / "c/tools/cascade/targeted_discrimination.py",
                 "--probe", receipt], condition, 45, child_env)
            data = json.loads(receipt.read_text(encoding="utf-8"))
            report["probes"].append({"condition": condition, **data})
            checkpoint()
        source, fixture = c / "qwen36_tiny_v320", c / "qwen36_tiny_v320_c"
        run([python, c / "tools/make_qwen36_tiny.py", "--out", source, "--ref-mode", "full",
             "--vocab", "320", "--seed", "20260817", "--emit-ref", source / "ref_full.json"],
            "generate-independent-v320", 60, env)
        run([python, c / "tools/convert_qwen36.py", "--model", source, "--out", fixture, "--ebits", "8"],
            "convert-v320", 30, env)
        config = json.loads((fixture / "config.json").read_text(encoding="utf-8"))
        assert config.get("text_config", config)["vocab_size"] == 320
        report["fixture_files"] = {
            str(p.relative_to(c)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": digest(p)}
            for directory in (source, fixture) for p in directory.rglob("*") if p.is_file()}
        selected = private / "selected.json"
        selected.write_text(json.dumps({"selectors": ["tests.test_qwen36_prefix_store.Qwen36PrefixStoreTest"]}))
        outcomes = private / "prefix-outcomes.json"
        child_env = dict(env, OS="Windows_NT", QWEN36_TINY=str(fixture), DORY_CPU_SAMPLE_RADIX="1")
        run([sys.executable, "-X", "utf8", ROOT / "c/tools/cascade/discriminate_regression.py",
             "--worker", outcomes, "--plan", selected], "unchanged-prefix-store-v320", 60, child_env)
        data = json.loads(outcomes.read_text(encoding="utf-8"))
        report["prefix_tests_run"] = data["tests_run"]
        report["prefix_outcomes"] = [{"id": r["id"], "status": r["status"],
                                     "private_detail_sha256": hashlib.sha256(r["detail"].encode()).hexdigest()}
                                    for r in data["outcomes"]]
        assert data["tests_run"] == 6 and len(data["outcomes"]) == 6
        assert all(r["status"] == "pass" for r in data["outcomes"]), "No skipped/error contract credit"
        report["complete"] = True
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({k: report.get(k) for k in
                          ("complete", "prefix_tests_run", "OLMOE_rule_identical_to_base", "wall_s", "error", "G5")}))


if __name__ == "__main__":
    main()
