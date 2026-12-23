"""Frozen CPU regression block; absent fixtures/failures never count as passes."""
import argparse
import ctypes
from ctypes import wintypes as W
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
from prepare_retained import normalize_header

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/experiments/cascade"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discovery(receipt):
    """Runs in private c cwd; checkpoint individual outcomes even on interruption."""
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
            if err is not None:
                self.record(subtest, "subtest_failure", self._exc_info_to_string(err, test))

        def addExpectedFailure(self, test, err):
            super().addExpectedFailure(test, err)
            self.record(test, "expected_failure", self._exc_info_to_string(err, test))

        def addUnexpectedSuccess(self, test):
            super().addUnexpectedSuccess(test)
            self.record(test, "unexpected_success")

    rows = []
    sys.path.insert(0, str(Path.cwd()))
    suite = unittest.defaultTestLoader.discover("tests", "test_*.py")
    result = unittest.TextTestRunner(verbosity=2, resultclass=Result).run(suite)
    receipt.write_text(json.dumps({
        "outcomes": rows, "tests_run": result.testsRun,
        "successful": result.wasSuccessful(),
        "counts": {s: sum(r["status"] == s for r in rows) for s in
                   ("pass", "skip", "failure", "error", "subtest_failure",
                    "expected_failure", "unexpected_success")}
    }, indent=2) + "\n")
    return 0 if result.wasSuccessful() else 1


class OwnedJob:
    """Windows kill-on-close job owns child trees, including failed test servers."""
    def __init__(self):
        class Basic(ctypes.Structure):
            _fields_ = [("time1", ctypes.c_int64), ("time2", ctypes.c_int64),
                        ("flags", W.DWORD), ("min_ws", ctypes.c_size_t),
                        ("max_ws", ctypes.c_size_t), ("active", W.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", W.DWORD),
                        ("scheduling", W.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(x, ctypes.c_uint64) for x in
                        ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]

        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", IO), ("process_memory", ctypes.c_size_t),
                        ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t),
                        ("peak_job", ctypes.c_size_t)]

        self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k.CreateJobObjectW.argtypes = [ctypes.c_void_p, W.LPCWSTR]
        self.k.CreateJobObjectW.restype = W.HANDLE
        self.k.SetInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD]
        self.k.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
        self.k.CloseHandle.argtypes = [W.HANDLE]
        self.handle = self.k.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = Extended()
        info.basic.flags = 0x2000
        if not self.k.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, process):
        if not self.k.AssignProcessToJobObject(self.handle, W.HANDLE(int(process._handle))):
            process.kill()
            process.wait()
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            self.k.CloseHandle(self.handle)
            self.handle = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--discover", type=Path)
    parser.add_argument("--cc")
    args = parser.parse_args()
    if args.discover:
        return discovery(args.discover)
    assert os.name == "nt", "This frozen configuration is Windows-only"
    target = OUT / "regression-cpu.json"
    assert not target.exists(), "No implicit rerun/overwrite"
    plan = json.loads((OUT / "regression-plan.json").read_text())
    build = json.loads((OUT / "retained-build.json").read_text())
    cc = args.cc or build["steps"][0]["command"][0]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    raw = subprocess.check_output(["git", "archive", "--format=zip", commit], cwd=ROOT)
    home = Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"
    private = Path(tempfile.mkdtemp(prefix="cascade-regression-", dir=home))
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        archive.extractall(private)
    c = private / "c"
    assert normalize_header((c / "qwen36_sample.h").read_text()) == normalize_header(
        (ROOT / "c/qwen36_sample.h").read_text())
    flags = [f for f in build["flags"] if f != "-DCOLI_CUDA"]
    link = build["link_flags"]
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2",
               COLI_NO_OMP_TUNE="1", COLI_CUDA="0", COLI_CUDA_CHAIN="0",
               COLI_VULKAN="0", COLI_VK_CHAIN="0", USAGE_SAVE="0")
    env["PATH"] = str(Path(cc).parent) + os.pathsep + env["PATH"]
    began = time.perf_counter()
    report = {"experiment": plan["id"], "source_commit": commit,
              "plan_sha256": sha(OUT / "regression-plan.json"), "private_directory": str(private),
              "flags": flags, "link_flags": link, "steps": [], "completed": False,
              "GPU_model_starts": 0, "installed_changes": False, "G5": "HOLD: partial configured CPU block"}

    def checkpoint():
        report["wall_s"] = time.perf_counter() - began
        target.write_text(json.dumps(report, indent=2) + "\n")

    def run(command, name, timeout, extra=None):
        remaining = 900 - (time.perf_counter() - began)
        if remaining <= 0:
            raise TimeoutError("campaign wall budget")
        log = private / (name + ".log")
        start = time.perf_counter()
        job = OwnedJob()
        process = None
        timed_out = False
        try:
            with log.open("wb") as stream:
                process = subprocess.Popen([str(x) for x in command], cwd=c,
                                           env=dict(env, **(extra or {})),
                                           stdout=stream, stderr=subprocess.STDOUT)
                job.assign(process)
                try:
                    process.wait(timeout=min(timeout, remaining))
                except subprocess.TimeoutExpired:
                    timed_out = True
        finally:
            job.close()
            if process:
                process.wait(timeout=10)
        result = {"name": name, "command": [str(x) for x in command],
                  "exit_code": process.returncode, "timed_out": timed_out,
                  "wall_s": time.perf_counter() - start, "log_sha256": sha(log),
                  "private_log": log.name, "job_tree_closed": True}
        report["steps"].append(result)
        checkpoint()
        print(json.dumps(result), flush=True)
        if timed_out:
            raise TimeoutError(name)
        return result

    try:
        for name in plan["c_fixtures"]:
            exe = c / "tests" / (name + ".exe")
            result = run([cc, *flags, c / "tests" / (name + ".c"), "-o", exe, *link],
                         name + "-build", 120)
            if result["exit_code"]:
                continue
            selectors = (None, "1", "other") if name in plan["c_fixtures"][:2] else ("1",)
            for selector in selectors:
                extra = {"DORY_CPU_SAMPLE_RADIX": selector} if selector is not None else {}
                command = [exe]
                if name.endswith("_radix"):
                    command.append("radix" if selector == "1" else "qsort")
                run(command, name + "-" + str(selector), 60, extra)
        outcomes = private / "python-outcomes.json"
        result = run([sys.executable, c / "tools/cascade/run_regression.py", "--discover", outcomes],
                     "python-discovery", 600,
                     {"DORY_CPU_SAMPLE_RADIX": "1", "QWEN36_RADIX_REQUIRED": "1"})
        if outcomes.exists():
            data = json.loads(outcomes.read_text())
            report["python"] = data
            report["private_outcomes_sha256"] = sha(outcomes)
        report["completed"] = True
        report["configured_checks_successful"] = all(s["exit_code"] == 0 for s in report["steps"])
        report["limits"] = plan["decision"]["unresolved"]
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
    return 0


if __name__ == "__main__":
    sys.exit(main())
