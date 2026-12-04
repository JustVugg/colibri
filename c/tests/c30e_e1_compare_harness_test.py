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
PREFIX = (C.parent.parent / "c30e-e1-evidence" / "first-divergence" / "prefix36.json")
sys.path.insert(0, str(C / "tools"))
import c30e_e1_compare as compare
from c30e_e1_memory import DarwinMemory

STUB = '''#!/bin/sh
env | grep -E '^(COLI_METAL_IQ2_XXS_BATCH|COLI_METAL_IQ2_XXS|COLI_METAL_IQ2_ZC_REG|Q36_E1_ACCOUNTING|Q36_IQ2_VERBOSE|PPL|OMP_NUM_THREADS|Q36_KV)=' > "$C30E_TEST_ENV_OUT"
echo "[qwen36 iq2] requested=1 backend_initialized=1 registration_state=1 eligible_matrices=4 ineligible_matrices=0 confirmed_dispatched_completed_host_matrices=3 pending_cpu=0" >&2
echo "[qwen36 c30e-e1-iq2] operations=4 invalid=0 registration_intervals=2 prefill=GPU:8/CPU:0/DISCARDED_GPU:0 decode=GPU:8/CPU:0/DISCARDED_GPU:0" >&2
for p in "$C30E_TOKEN_TRACE" "$C30E_LAYER_TRACE" "$C30E_OP_DUMP" "$C30E_ROUTER_TRACE" "$C30E_STATE_TRACE"; do echo stub > "$p"; done
if [ -n "$C30E_TEST_NUMERIC_FILE" ]; then cp "$C30E_TEST_NUMERIC_FILE" "$C30E_STATE_NUMERIC"; else printf 'forward pos=0 rows=8 kv_len=8 prefix_len=8 ncap=4\\nforward pos=0 layer=0 kind=rec n=4 1 2 3 4\\nforward pos=0 layer=0 kind=conv n=4 1 2 3 4\\nforward pos=0 layer=1 kind=kvK n=4 1 2 3 4\\nforward pos=0 layer=1 kind=kvV n=4 1 2 3 4\\n' > "$C30E_STATE_NUMERIC"; fi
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
        for k in ("C30E_TEST_EXIT", "C30E_TEST_SLEEP", "C30E_TEST_NUMERIC_FILE"):
            os.environ.pop(k, None)
            self.addCleanup(os.environ.pop, k, None)
        self.cmds = []
        host = mock.patch.object(DarwinMemory, "host",
                                 lambda _: {"free": compare.free_pct(), "swap": compare.swap_mib()})
        host.start()
        self.addCleanup(host.stop)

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
                "--batch", "1", "--no-backend-check", "--execute", "--arms", arms,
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

    def test_open_admission_never_launches_without_authorization(self):
        for run_id, flags in (("default", []), ("explicit-check", ["--check-only"])):
            args = [a for a in self.args(run_id) if a != "--execute"] + flags
            with mock.patch.multiple(compare, free_pct=lambda: 60, swap_mib=lambda: 2400,
                                     sh=self.sh), \
                 mock.patch.object(compare.subprocess, "Popen", side_effect=AssertionError("engine launch")):
                self.assertEqual(compare.main(args), 0)
            self.assertTrue(self.result(run_id)["admission"]["ok"])
            self.assertEqual(self.result(run_id)["outcome"], "check_only")
            self.assertFalse(self.env_out.exists())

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
        self.assertEqual(rec["backend_evidence"]["confirmed_dispatched_completed_host_matrices"], 3)
        self.assertEqual(rec["backend_evidence"]["phases"]["prefill"]["gpu"], 8)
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

    def test_preserved_accounting_and_phase_negatives(self):
        log = C.parent.parent / "c30e-e1-evidence/first-divergence/v10-metal-reject.log"
        if not log.exists():
            self.skipTest("preserved external evidence unavailable")
        ev = compare.backend_evidence(log.read_text())
        self.assertEqual(ev["registration_intervals"], 78)
        self.assertEqual(ev["invalid"], 0)
        self.assertEqual(ev["phases"]["verify"]["gpu"], 372736)
        self.assertEqual(ev["phases"]["verify"]["discarded_gpu"], 0)
        ev.update(requested=1, backend_initialized=1, registration_state=1, pending_cpu=0)
        self.assertTrue(all(compare.verify_backend(ev, True, True).values()))
        ev["phases"]["verify"]["gpu"] = 0
        ev["phases"]["verify"]["discarded_gpu"] = 100
        self.assertFalse(compare.verify_backend(ev, True, True)["verify"])
        ev["invalid"] = 1
        self.assertFalse(compare.verify_backend(ev, True, True)["accounting_valid"])

    def test_inherited_controls_are_cleared(self):
        with mock.patch.dict(os.environ, {"C30E_VERIFY_AT": "99",
                                         "C30E_VERIFY_ACCEPT": "1",
                                         "C30E_FORCE_CPU_AT": "8",
                                         "C30E_TRACE_FROM": "99"}):
            with mock.patch.multiple(compare, free_pct=lambda: 60, swap_mib=lambda: 2400,
                                     sh=self.sh):
                self.assertEqual(compare.main(self.args()), 0)
        env = self.result()["arms"]["cpu-ordinary"]["env"]
        for key in ("C30E_VERIFY_AT", "C30E_VERIFY_ACCEPT", "C30E_FORCE_CPU_AT",
                    "C30E_TRACE_FROM"):
            self.assertIsNone(env[key])

    def numeric_file(self, spec):
        lines = []
        for req in spec["checkpoints"]:
            for pos in req["positions"]:
                lines.append(f"{req['event']} pos={pos} rows=1 kv_len=2 prefix_len=2 ncap=4")
                for layer, kind in ((0, "rec"), (0, "conv"), (1, "rec"), (1, "conv"),
                                    (3, "kvK"), (3, "kvV")):
                    lines.append(f"{req['event']} pos={pos} layer={layer} kind={kind} "
                                 f"n=4 1 2 3 4")
        p = self.root / "complete.numeric"
        p.write_text("\n".join(lines) + "\n")
        return p

    def test_expected_coverage_is_arm_specific(self):
        spec = compare.expected_coverage(PREFIX, None)
        self.assertIn("forward", [x["event"] for x in spec["checkpoints"]])
        self.assertIn("controlled_reject", spec["forbidden_events"])
        rspec = compare.expected_coverage(PREFIX, "34")
        events = [x["event"] for x in rspec["checkpoints"]]
        self.assertIn("before_settle_first_row_kv", events)
        self.assertIn("controlled_reject", events)
        self.assertEqual(rspec["forbidden_events"], ["controlled_accept"])
        d = json.loads(PREFIX.read_text())
        self.assertEqual(spec["checkpoints"][0]["positions"],
                         [0] + list(range(len(d["prompt_ids"]), len(d["full_ids"]) - 1)))
        self.assertEqual(spec["checkpoints"][0]["positions"], [0] + list(range(8, 37)))

    def test_exact_record_coverage_and_final_position(self):
        state_spec = importlib.util.spec_from_file_location(
            "state_compare", C / "tools/c30e_e1_state_compare.py")
        state = importlib.util.module_from_spec(state_spec)
        state_spec.loader.exec_module(state)
        cov = compare.expected_coverage(PREFIX, None)
        p = self.numeric_file(cov)
        self.assertTrue(state.coverage_check(state.load(p), cov, "ok")["ok"])
        original = p.read_text()
        for text in (original.replace("layer=1 kind=conv", "layer=1 kind=kvV", 1),
                     original.replace("layer=3 kind=kvK", "layer=3 kind=rec", 1),
                     original.replace("n=4 1 2 3 4", "n=3 1 2 3", 1),
                     original + "forward pos=37 rows=1 kv_len=38 prefix_len=38 ncap=4\n"):
            p.write_text(text)
            self.assertFalse(state.coverage_check(state.load(p), cov, "bad")["ok"])
            self.assertFalse(state.compare(p, p, "a", "b", 0, cov)["clean"])

    def test_process_listing_failure_blocks_admission(self):
        def bad_ps(*a, timeout=10):
            if a[:2] == ("ps", "-axo"):
                return 1, ""
            return self.sh(*a, timeout=timeout)
        with mock.patch.multiple(compare, free_pct=lambda: 60, swap_mib=lambda: 2400,
                                 sh=bad_ps), \
             mock.patch.object(compare.subprocess, "Popen", side_effect=AssertionError("launch")):
            self.assertEqual(compare.main(self.args()), 2)
        self.assertFalse(self.result()["admission"]["ok"])

    def test_backend_batch_and_required_metadata(self):
        ev = compare.backend_evidence(
            "[qwen36 iq2] requested=1 backend_initialized=1 registration_state=1 pending_cpu=0\n"
            "[qwen36 c30e-e1-iq2] operations=2 invalid=0 registration_state=1 registration_intervals=1 "
            "registration_failed=0 registration_bytes=132 "
            "prefill=GPU:0/CPU:8/DISCARDED_GPU:0 "
            "decode=GPU:8/CPU:0/DISCARDED_GPU:0 "
            "verify=GPU:0/CPU:8/DISCARDED_GPU:0 units=output_row_dot_products\n")
        self.assertTrue(all(compare.verify_backend(ev, True, True, "0").values()))
        self.assertFalse(compare.verify_backend(ev, True, True, "1")["prefill"])
        self.assertFalse(compare.verify_backend(ev, True, True, "1")["verify"])
        for key, bad in (("pending_cpu", 1), ("registration_failed", 1),
                         ("registration_bytes", 0), ("registration_intervals", 0),
                         ("registration_state", 0), ("accounting_registration_state", 0),
                         ("invalid", 1)):
            changed = dict(ev, **{key: bad})
            self.assertFalse(all(compare.verify_backend(changed, True, True, "0").values()), key)

    def test_incomplete_numeric_trace_is_rejected(self):
        args = self.args() + ["--numeric-trace"]
        with mock.patch.multiple(compare, free_pct=lambda: 60, swap_mib=lambda: 2400,
                                 sh=self.sh):
            rc = compare.main(args)
        self.assertEqual(rc, 1)
        rec = self.result()["arms"]["cpu-ordinary"]
        self.assertEqual(rec["status"], "incomplete")
        self.assertFalse(rec["coverage"]["clean"])
        self.assertTrue(rec["coverage"]["coverage"])

    def test_complete_numeric_trace_with_coverage_passes(self):
        spec = compare.expected_coverage(PREFIX, None)
        os.environ["C30E_TEST_NUMERIC_FILE"] = str(self.numeric_file(spec))
        args = self.args() + ["--numeric-trace"]
        with mock.patch.multiple(compare, free_pct=lambda: 60, swap_mib=lambda: 2400,
                                 sh=self.sh):
            rc = compare.main(args)
        self.assertEqual(rc, 0)
        rec = self.result()["arms"]["cpu-ordinary"]
        self.assertEqual(rec["status"], "completed")
        self.assertTrue(rec["coverage"]["clean"])

    def test_cleanup_failure_blocks_completion(self):
        def failed_ollama(*a, timeout=10):
            if a[:2] == ("ollama", "ps"):
                return 1, "unavailable"
            return self.sh(*a, timeout=timeout)
        with mock.patch.multiple(compare, free_pct=lambda: 60, swap_mib=lambda: 2400,
                                 sh=failed_ollama):
            self.assertEqual(compare.main(self.args()), 1)
        self.assertEqual(self.result()["outcome"], "incomplete")


if __name__ == "__main__":
    unittest.main(verbosity=2)
