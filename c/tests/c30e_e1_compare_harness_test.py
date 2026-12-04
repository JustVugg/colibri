#!/usr/bin/env python3
"""Bounded self-tests for the C30e E1 comparison harness.

No model, GPU or service is used. A stub executable stands in for the engine so
admission, evidence isolation, environment control, status classification,
monitoring and cleanup contracts can be verified independently.
"""
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

C = pathlib.Path(__file__).resolve().parents[1]
TOOL = C / "tools" / "c30e_e1_compare.py"
PREFIX = (C.parent.parent / "c30e-e1-evidence" / "first-divergence" / "prefix36.json")
spec = importlib.util.spec_from_file_location("c30e_e1_compare", TOOL)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)

STUB = '''#!/bin/sh
env | grep -E '^(COLI_METAL_IQ2_XXS_BATCH|COLI_METAL_IQ2_XXS|COLI_METAL_IQ2_ZC_REG|Q36_E1_ACCOUNTING|Q36_IQ2_VERBOSE|PPL|OMP_NUM_THREADS|Q36_KV)=' > "$C30E_TEST_ENV_OUT"
echo "[qwen36 iq2] requested=1 backend_initialized=1 registration_state=1 registration_intervals=2 confirmed_dispatched_completed_host_matrices=3" >&2
echo "[qwen36 c30e-e1-iq2] operations=4 invalid=0 prefill=GPU:8/CPU:0 decode=GPU:0/CPU:0" >&2
if [ "${C30E_TEST_SLEEP:-0}" = 1 ]; then sleep 10; fi
exit "${C30E_TEST_EXIT:-0}"
'''


class ComparisonHarnessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="c30e-compare-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.stub = self.root / "stub-engine"
        self.stub.write_text(STUB)
        self.stub.chmod(0o755)
        self.env_out = self.root / "env.txt"
        os.environ["C30E_TEST_ENV_OUT"] = str(self.env_out)
        self.addCleanup(os.environ.pop, "C30E_TEST_ENV_OUT", None)
        for k in ("C30E_TEST_EXIT", "C30E_TEST_SLEEP"):
            os.environ.pop(k, None)
            self.addCleanup(os.environ.pop, k, None)
        self.cmds = []

    def sh(self, *a, timeout=10):
        self.cmds.append(tuple(a))
        if a[0] == "git":
            return 0, "testhash\n"
        if a[:2] == ("ps", "-axo"):
            return 0, "  PID COMMAND\n"
        if a[:2] == ("ollama", "ps"):
            return 0, "NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL\n"
        return 0, ""

    def args(self, run_id="r1", arms="cpu-ordinary"):
        return ["--evidence-dir", str(self.root / "evidence"), "--run-id", run_id,
                "--binary", str(self.stub), "--prefix", str(PREFIX),
                "--binary-sha", compare.sha(self.stub),
                "--prefix-sha", compare.sha(PREFIX),
                "--batch", "1", "--no-backend-check", "--arms", arms,
                "--timeout", "15"]

    def result(self, run_id="r1"):
        p = self.root / "evidence" / run_id / "comparison-result.json"
        return json.loads(p.read_text())

    def test_admission_blocks_without_launch(self):
        with mock.patch.multiple(compare, free_pct=lambda: 60, swap_mib=lambda: 3000,
                                 sh=self.sh):
            rc = compare.main(self.args())
        self.assertEqual(rc, 2)
        self.assertEqual(self.result()["outcome"], "not_admitted")
        self.assertFalse((self.root / "evidence" / "r1" / "cpu-ordinary.log").exists())
        self.assertTrue(all(c[0] not in ("pkill", "killall") for c in self.cmds))

    def test_evidence_isolation_and_status(self):
        with mock.patch.multiple(compare, free_pct=lambda: 60, swap_mib=lambda: 2400,
                                 sh=self.sh):
            self.assertEqual(compare.main(self.args()), 0)
            first = (self.root / "evidence" / "r1" / "comparison-result.json").read_bytes()
            self.assertEqual(compare.main(self.args()), 2)
        self.assertEqual(first,
                         (self.root / "evidence" / "r1" / "comparison-result.json").read_bytes())
        r = self.result()
        self.assertEqual(r["outcome"], "completed")
        self.assertEqual(r["arms"]["cpu-ordinary"]["status"], "completed")
        self.assertTrue(r["cleanup"]["ok"])
        self.assertEqual(r["manifest"]["batch"], "1")

    def test_batch_env_control_and_backend_evidence(self):
        with mock.patch.multiple(compare, free_pct=lambda: 60, swap_mib=lambda: 2400,
                                 sh=self.sh):
            rc = compare.main(self.args(arms="cpu-ordinary,metal-ordinary"))
        self.assertEqual(rc, 0)
        env = dict(ln.split("=", 1) for ln in self.env_out.read_text().splitlines())
        self.assertEqual(env["COLI_METAL_IQ2_XXS_BATCH"], "1")
        self.assertEqual(env["COLI_METAL_IQ2_XXS"], "1")
        self.assertEqual(env["COLI_METAL_IQ2_ZC_REG"], "1")
        self.assertEqual(env["Q36_IQ2_VERBOSE"], "1")
        rec = self.result()["arms"]["metal-ordinary"]
        self.assertEqual(rec["backend_evidence"]["confirmed_host_matrices"], 3)
        self.assertEqual(rec["backend_evidence"]["gpu_rows"], 8)
        self.assertEqual(rec["status"], "completed")

    def test_failed_arm_status(self):
        os.environ["C30E_TEST_EXIT"] = "3"
        with mock.patch.multiple(compare, free_pct=lambda: 60, swap_mib=lambda: 2400,
                                 sh=self.sh):
            rc = compare.main(self.args())
        self.assertEqual(rc, 1)
        self.assertEqual(self.result()["outcome"], "failed")
        self.assertEqual(self.result()["arms"]["cpu-ordinary"]["status"], "failed")

    def test_resource_abort_targets_own_pid(self):
        os.environ["C30E_TEST_SLEEP"] = "1"
        values = iter([60, 60] + [15] * 40)
        with mock.patch.multiple(compare, free_pct=lambda: next(values),
                                 swap_mib=lambda: 2400, sh=self.sh):
            rc = compare.main(self.args())
        self.assertEqual(rc, 1)
        r = self.result()
        self.assertEqual(r["outcome"], "resource_aborted")
        self.assertEqual(r["arms"]["cpu-ordinary"]["status"], "resource_aborted")
        self.assertEqual(len(r["terminated_pids"]), 1)
        self.assertTrue(all(c[0] not in ("pkill", "killall") for c in self.cmds))


if __name__ == "__main__":
    unittest.main(verbosity=2)
