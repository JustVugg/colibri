"""Validate only generated sampler dependencies; no full-suite or model rerun."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from run_full_regression import setup
from run_regression import OUT, OwnedJob


def main():
    target = OUT / "dependency-repair-results.json"
    assert not target.exists()
    plan_path = OUT / "dependency-repair-plan.json"
    plan = json.loads(plan_path.read_text())
    private, c, env, make, commit = setup({"Make_OS": "Windows_NT"})
    env["OS"] = "Windows_NT"
    result = {"experiment": plan["id"], "source_commit": commit,
              "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
              "private_directory": str(private), "steps": [], "dependency_checks": [],
              "complete": False, "GPU_jobs": 0, "old_negatives_waived": False,
              "G5": "HOLD: one Make dependency defect only"}
    began = time.perf_counter()

    def run(command, name, expected=0):
        remaining = 90 - (time.perf_counter() - began)
        if remaining <= 0:
            raise TimeoutError("dependency repair budget")
        log = private / (name + ".log")
        job, process = OwnedJob(), None
        try:
            with log.open("wb") as stream:
                process = subprocess.Popen([str(x) for x in command], cwd=c, env=env,
                                           stdout=stream, stderr=subprocess.STDOUT)
                job.assign(process)
                process.wait(timeout=remaining)
        finally:
            job.close()
            if process:
                process.wait(timeout=10)
            row = {"name": name, "exit_code": process.returncode if process else None,
                   "expected_exit_code": expected, "owned_job_closed": True,
                   "private_log": log.name, "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
            result["steps"].append(row)
            print(json.dumps(row), flush=True)
        assert row["exit_code"] == expected, name

    try:
        run([sys.executable, "-X", "utf8", "-m", "unittest", "-v",
             "tests.test_makefile_deps.GeneratedDepsWiringTest.test_no_generated_rule_lists_headers_by_hand"],
            "existing-header-policy")
        for name in ("test_qwen36_sample", "test_qwen36_sample_radix"):
            binary = "tests/" + name + ".exe"
            run([*make, binary], name + "-Make-build")
            dep = c / "tests" / (name + ".d")
            text = dep.read_text(encoding="utf-8").replace("\\\n", " ")
            headers = re.findall(r"\S*qwen36_sample\.h", text.split("\n", 1)[0])
            assert headers, "compiler .d omitted sampler header"
            header = headers[0]
            run([*make, "-q", binary], name + "-current")
            run([*make, "-q", "-W", header, binary], name + "-header-change-rebuild", expected=1)
            result["dependency_checks"].append({
                "binary": binary, "compiler_generated_header_path": header,
                "depfile_sha256": hashlib.sha256(dep.read_bytes()).hexdigest(),
                "current_before": True, "header_change_requires_rebuild": True})
        result["complete"] = True
    except BaseException as exc:
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        result["wall_s"] = time.perf_counter() - began
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: result.get(k) for k in ("complete", "dependency_checks", "error", "wall_s", "G5")}))


if __name__ == "__main__":
    main()
