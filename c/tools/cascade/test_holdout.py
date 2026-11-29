"""Cheap held-out plan/harness checks; no GPU or model starts."""
import copy
import hashlib
import json
from pathlib import Path
import unittest
from run_holdout import compare
from run_serving import validate_environment

OUT = Path(__file__).resolve().parents[3] / "docs/experiments/cascade"


class HoldoutTests(unittest.TestCase):
    def test_plan_is_new_fixed_workloads_not_repeated_pilot(self):
        plan = json.loads((OUT / "heldout-plan.json").read_text())
        new = json.loads((OUT / "heldout-prompts.json").read_text())
        old = json.loads((OUT / "serving-prompts.json").read_text())
        self.assertEqual(plan["environment"]["SEED"], "73")
        validate_environment(plan["environment"])
        self.assertEqual(plan["screen"]["process_order_per_block"], [0, 1, 1, 0])
        self.assertEqual(plan["budget"]["maximum_starts"], 10)
        self.assertFalse(plan["budget"]["automatic_retry"])
        self.assertEqual(len(plan["workload_blocks"]), 2)
        for block in plan["workload_blocks"]:
            text = new[block["prompt_key"]]
            self.assertNotIn(text, old.values())
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), block["utf8_sha256"])
        build = json.loads((OUT / "serving-build.json").read_text())
        self.assertEqual(build["artifacts"], plan["artifacts"])

    def test_correctness_gate_rejects_missing_or_wrong_output(self):
        request = {"output_sha256": "same", "prompt_tokens": 100, "generated_tokens": 32,
                   "limit_reached": 1, "diagnostic": {"token_hash": "same", "calls": 32, "rng_calls": 32}}
        a = {"requests": [copy.deepcopy(request), copy.deepcopy(request)]}
        b = copy.deepcopy(a)
        compare(a, b)
        with self.assertRaises(RuntimeError):
            compare({"requests": []}, {"requests": []})
        b["requests"][1]["diagnostic"]["rng_calls"] = 33
        with self.assertRaisesRegex(RuntimeError, "rng_calls"):
            compare(a, b)
        b = copy.deepcopy(a)
        b["requests"][1]["output_sha256"] = "wrong"
        with self.assertRaisesRegex(RuntimeError, "output_sha256"):
            compare(a, b)

    def test_capacity_failure_is_preserved_not_retried(self):
        screen = json.loads((OUT / "heldout-screen.json").read_text())
        continuation = json.loads((OUT / "heldout-continuation.json").read_text())
        self.assertFalse(screen["complete"])
        self.assertIn("CONTEXT_EXCEEDED prompt_tokens=2083", screen["error"]["message"])
        self.assertEqual(len(screen["pairs"]), 2)
        self.assertEqual(continuation["eligible_profile_blocks"], ["heldout_mid"])
        self.assertEqual(continuation["cancelled_blocks"], ["heldout_long"])
        self.assertFalse(continuation["retry_failed_block"])
        self.assertEqual(continuation["additional_starts_maximum"], 1)
        self.assertEqual(screen["runs"][-1]["requests"], [])


if __name__ == "__main__":
    unittest.main()
