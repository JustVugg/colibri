"""Three frozen failure-only baseline/configuration cells; never run full discovery."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from run_regression import ROOT, OUT, OwnedJob


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def worker(plan_path, receipt):
    plan = json.loads(plan_path.read_text())
    sys.path.insert(0, str(Path.cwd()))
    rows = []

    class Result(unittest.TextTestResult):
        def record(self, test, status, detail=""):
            rows.append({"id": test.id(), "status": status, "detail": detail})
            receipt.write_text(json.dumps({"outcomes": rows}, indent=2) + "\n")

        def addSuccess(self, test):
            super().addSuccess(test)
            self.record(test, "pass")

        def addSkip(self, test, reason):
            super().addSkip(test, reason)
            self.record(test, "skip", reason)

        def addFailure(self, test, err):
            super().addFailure(test, err)
            self.record(test, "failure", self._exc_info_to_string(err, test))

        def addError(self, test, err):
            super().addError(test, err)
            self.record(test, "error", self._exc_info_to_string(err, test))

        def addSubTest(self, test, subtest, err):
            super().addSubTest(test, subtest, err)
            if err:
                self.record(subtest, "subtest_failure", self._exc_info_to_string(err, test))

    suite = unittest.defaultTestLoader.loadTestsFromNames(plan["selectors"])
    result = unittest.TextTestRunner(verbosity=2, resultclass=Result).run(suite)
    receipt.write_text(json.dumps({"tests_run": result.testsRun,
                                  "outcomes": rows, "successful": result.wasSuccessful()}, indent=2) + "\n")
    return 0 if result.wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--plan", type=Path, default=OUT / "discrimination-plan.json")
    args = parser.parse_args()
    if args.worker:
        return worker(args.plan, args.worker)
    assert os.name == "nt"
    destination = OUT / "discrimination-results.json"
    assert not destination.exists(), "No implicit retry/overwrite"
    plan = json.loads(args.plan.read_text())
    triage = json.loads((OUT / "regression-triage.json").read_text())
    old = json.loads((OUT / "regression-summary.json").read_text())
    build = json.loads((OUT / "retained-build.json").read_text())
    cc = Path(build["steps"][0]["command"][0])
    assert cc.is_file()
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", COLI_CUDA="0",
               COLI_CUDA_CHAIN="0", COLI_NO_OMP_TUNE="1", USAGE_SAVE="0",
               DORY_CPU_SAMPLE_RADIX="1", QWEN36_RADIX_REQUIRED="1")
    env["PATH"] = str(cc.parent) + os.pathsep + env["PATH"]
    private = Path(tempfile.mkdtemp(prefix="cascade-discriminate-",
                                  dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
    plan_copy = private / "plan.json"
    plan_copy.write_bytes(args.plan.read_bytes())
    began = time.perf_counter()
    report = {"experiment": plan["id"], "plan_sha256": sha(args.plan.read_bytes()),
              "runner_sha256": sha(Path(__file__).read_bytes()),
              "prior_receipt_sha256": old["raw_receipt_sha256"],
              "private_directory": str(private), "cells": [], "complete": False,
              "G5": "HOLD: discrimination only; required model/full-suite fixtures unresolved",
              "GPU_model_starts": 0, "production_changes": False, "promoted": False}

    def checkpoint():
        report["wall_s"] = time.perf_counter() - began
        destination.write_text(json.dumps(report, indent=2) + "\n")

    checkpoint()
    try:
        for index, cell in enumerate(plan["cells"]):
            corrected = cell["configuration"] == "corrected"
            rev = plan[cell["source"]]
            raw = subprocess.check_output(["git", "-c", "core.autocrlf=" + ("false" if corrected else "true"),
                                           "archive", "--format=zip", rev], cwd=ROOT)
            directory = private / str(index)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                archive.extractall(directory)
            checks = []
            for entry in triage["source_checks"] + triage["template_checks"]:
                path = entry["path"]
                expected = entry.get("private_snapshot_sha256", entry.get("observed_sha256"))
                if corrected:
                    expected = sha(subprocess.check_output(["git", "show", rev + ":" + path], cwd=ROOT))
                observed = sha((directory / path).read_bytes())
                checks.append({"path": path, "expected_sha256": expected,
                               "observed_sha256": observed, "passed": expected == observed})
            assert all(c["passed"] for c in checks), "snapshot byte identity mismatch before test start"
            assert not list((directory / "c").glob("*.exe"))
            assert not list((directory / "c").glob("*.dll"))
            child_env = dict(env)
            if corrected:
                child_env["CC"] = str(cc)
            else:
                child_env.update(OMP_NUM_THREADS="2", COLI_VULKAN="0", COLI_VK_CHAIN="0")
            receipt = private / f"outcomes-{index}.json"
            log = private / f"cell-{index}.log"
            row = {**cell, "source_commit": rev, "identity_checks": checks,
                   "selector": "1", "CC": str(cc) if corrected else None}
            report["cells"].append(row)
            checkpoint()
            remaining = 600 - (time.perf_counter() - began)
            if remaining <= 0:
                raise TimeoutError("campaign budget")
            job = OwnedJob()
            proc = None
            start = time.perf_counter()
            timed_out = False
            try:
                with log.open("wb") as stream:
                    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                             "--worker", str(receipt), "--plan", str(plan_copy)],
                                            cwd=directory / "c", env=child_env,
                                            stdout=stream, stderr=subprocess.STDOUT)
                    job.assign(proc)
                    try:
                        proc.wait(timeout=min(180, remaining))
                    except subprocess.TimeoutExpired:
                        timed_out = True
            finally:
                job.close()
                if proc:
                    proc.wait(timeout=10)
                row.update(wall_s=time.perf_counter() - start,
                           exit_code=proc.returncode if proc else None,
                           timed_out=timed_out, owned_job_closed=True,
                           private_log=log.name, log_sha256=sha(log.read_bytes()))
                if receipt.exists():
                    data = json.loads(receipt.read_text())
                    row["tests_run"] = data.get("tests_run")
                    row["outcomes"] = [
                        {"id": r["id"], "status": r["status"],
                         "private_detail_sha256": sha(r["detail"].encode())}
                        for r in data["outcomes"]]
                    row["counts"] = {s: sum(r["status"] == s for r in data["outcomes"])
                                     for s in ("pass", "skip", "failure", "error", "subtest_failure")}
                    row["private_outcomes_sha256"] = sha(receipt.read_bytes())
                checkpoint()
            print(json.dumps({k: row.get(k) for k in
                              ("source", "configuration", "tests_run", "counts", "wall_s", "timed_out")}), flush=True)
            if timed_out:
                raise TimeoutError("cell timeout, no retry")
        report["complete"] = True
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
    return 0


if __name__ == "__main__":
    sys.exit(main())
