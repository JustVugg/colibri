"""Cheap held-out plan/harness checks; no GPU or model starts."""
import copy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from run_holdout import compare
from run_serving import validate_environment
from token_preflight import check_budgets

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

    def test_completed_pairs_and_candidate_on_profile(self):
        screen = json.loads((OUT / "heldout-screen.json").read_text())
        profile = json.loads((OUT / "heldout-profile.json").read_text())
        plan_bytes = (OUT / "heldout-plan.json").read_bytes()
        lf = plan_bytes.replace(b"\r\n", b"\n")
        # Git text checkout can transport CRLF as LF; accept only those exact forms.
        hashes = {hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}
        self.assertIn(screen["plan_sha256"], hashes)
        self.assertEqual(screen["plan_sha256"], profile["plan_sha256"])
        for pair in screen["pairs"]:
            group = [r for r in screen["runs"] if r["block"] == pair["block"] and r["repeat"] == pair["repeat"]]
            off = next(r for r in group if r["radix"] == 0)
            on = next(r for r in group if r["radix"] == 1)
            compare(off, on)
            self.assertEqual(pair["request_rate_change_pct"],
                             100*(off["requests"][1]["wall_s"]/on["requests"][1]["wall_s"]-1))
        self.assertTrue(profile["complete"])
        self.assertEqual(len(profile["runs"]), 1)
        post = profile["runs"][0]
        self.assertEqual(post["block"], "heldout_mid")
        for candidate in [r for r in screen["runs"] if r["block"] == "heldout_mid" and r["radix"] == 1]:
            compare(candidate, post)
        sampled = post["requests"][1]
        self.assertEqual(sampled["diagnostic"]["profile"], 1)
        self.assertAlmostEqual(sampled["sampler_fraction_request_wall"],
                               sampled["diagnostic"]["sampler_s"] / sampled["wall_s"])
        summary = json.loads((OUT / "heldout-summary.json").read_text())
        self.assertFalse(summary["screen_complete"])
        self.assertFalse(summary["promoted"])
        self.assertAlmostEqual(summary["blocks"][0]["candidate_on_profile"]["sampler_fraction_request"],
                               sampled["sampler_fraction_request_wall"])
        ledger = json.loads((OUT / "heldout-start-ledger.json").read_text())
        self.assertEqual(len(ledger["attempts"]), 6)
        self.assertLessEqual(len(ledger["attempts"]), ledger["maximum_starts"])
        self.assertTrue(json.loads((OUT / "heldout-preservation.json").read_text())["passed"])
        audit = json.loads((OUT / "heldout-runtime-audit.json").read_text())
        self.assertTrue(audit["passed"])
        self.assertEqual(len(audit["runs"]), 6)
        self.assertTrue(all(r["owned_process_exited"] for r in screen["runs"] + profile["runs"]))

    def test_native_token_only_guard_matches_observed_engine_counts(self):
        qualified = json.loads((OUT / "token-budget-qualification.json").read_text())
        self.assertTrue(qualified["passed"])
        self.assertEqual(qualified["gpu_jobs"], 0)
        self.assertEqual(qualified["model_loads"], 0)
        self.assertEqual([c["result"]["native_prompt_tokens"] for c in qualified["cases"]], [51, 1437, 263, 2083])
        self.assertEqual(qualified["cases"][-1]["exit_code"], 4)
        preflight = json.loads((OUT / "heldout-token-preflight.json").read_text())
        self.assertFalse(preflight["fits_all"])
        self.assertTrue(preflight["prompts"]["heldout_mid"]["fits"])
        self.assertFalse(preflight["prompts"]["heldout_long"]["fits"])
        self.assertEqual(preflight["model_loads"], 0)
        self.assertEqual(preflight["gpu_jobs"], 0)

    def test_stale_token_probe_is_rejected_before_any_child(self):
        with patch("token_preflight.fingerprint", return_value="stale"), \
             patch("token_preflight.subprocess.run") as child:
            with self.assertRaisesRegex(RuntimeError, "binary"):
                check_budgets({"example": "hello"}, Path("not-opened.json"))
            child.assert_not_called()


if __name__ == "__main__":
    unittest.main()
