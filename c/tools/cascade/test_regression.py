"""Ownership gates for the configured CPU regression block; no inference."""
import ctypes
from ctypes import wintypes as W
import json
import os
import subprocess
import sys
import time
import unittest
from run_regression import OwnedJob, OUT


class RegressionTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows job ownership gate")
    def test_kill_on_close_owns_parent_and_descendant(self):
        # Job-close termination may return exit=0: exit code alone is not evidence.
        script = (
            "import subprocess,sys,time,json;"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
            "print(json.dumps({'pid':p.pid}),flush=True);time.sleep(60)"
        )
        job = OwnedJob()
        process = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE)
        child_handle = None
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
        k.OpenProcess.restype = W.HANDLE
        k.WaitForSingleObject.argtypes = [W.HANDLE, W.DWORD]
        k.CloseHandle.argtypes = [W.HANDLE]
        try:
            job.assign(process)
            child = json.loads(process.stdout.readline())
            child_handle = k.OpenProcess(0x00100000, False, child["pid"])
            self.assertTrue(child_handle)
            began = time.perf_counter()
            job.close()
            process.wait(timeout=10)
            self.assertEqual(k.WaitForSingleObject(child_handle, 10000), 0)
            self.assertLess(time.perf_counter() - began, 20)
        finally:
            job.close()
            process.wait(timeout=10)
            process.stdout.close()
            if child_handle:
                k.CloseHandle(child_handle)

    def test_plan_is_bounded_and_explicitly_partial(self):
        plan = json.loads((OUT / "regression-plan.json").read_text())
        self.assertEqual(plan["budget"]["GPU_model_starts"], 0)
        self.assertFalse(plan["budget"]["automatic_retry"])
        self.assertIn("not completion", plan["purpose"])
        self.assertIn("test_qwen36_sample_radix", plan["c_fixtures"])
        self.assertIn("torch", plan["python"]["known_missing_before_execution"])

    @unittest.skipUnless((OUT / "regression-summary.json").exists(), "CPU regression receipt not yet published")
    def test_curated_receipt_preserves_failures_without_G5_credit(self):
        summary = json.loads((OUT / "regression-summary.json").read_text())
        self.assertIn("HOLD", summary["G5"])
        self.assertFalse(summary["promoted"])
        self.assertEqual(summary["GPU_model_starts"], 0)
        self.assertFalse(summary["installed_changes"])
        pointer = json.loads((OUT / "regression-cpu.json").read_text())
        self.assertEqual(summary["raw_receipt_sha256"], pointer["raw_receipt_sha256"])
        for row in summary["outcomes"]:
            self.assertNotIn("detail", row)
            self.assertEqual(len(row["private_detail_sha256"]), 64)
        for status, count in summary["python_counts"].items():
            self.assertEqual(count, sum(r["status"] == status for r in summary["outcomes"]))


if __name__ == "__main__":
    unittest.main()
