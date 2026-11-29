"""Configured-regression admission and ledger gates, not model/GPU execution."""
import json
import unittest
from run_full_regression import APPENDED, classify_skip
from run_regression import OUT


class FullRegressionTests(unittest.TestCase):
    def test_no_native_or_python_inventory_is_silently_filtered(self):
        self.assertIn("cascade-build: $(TEST_BINS)", APPENDED)
        self.assertIn("$(RANSLIB)", APPENDED)
        self.assertIn("test_qwen36_sample_radix", APPENDED)
        plan = json.loads((OUT / "full-regression-plan.json").read_text())
        self.assertEqual(plan["budget"]["GPU_jobs"], 0)
        self.assertFalse(plan["budget"]["automatic_retry"])
        self.assertIn("All78", plan["skip_ledger"]["mandatory"])
        self.assertIn("Not a pass", plan["skip_ledger"]["known_capability"]["credit"])

    def test_skip_classifications_never_claim_pass(self):
        self.assertEqual(classify_skip("this engine resumes only from the end of what it holds"),
                         "known_capability_not_passed")
        self.assertEqual(classify_skip("torch is not installed"), "dependency_unavailable")
        self.assertEqual(classify_skip("tiny fixture missing"), "fixture_or_model_unavailable")
        self.assertEqual(classify_skip("qwen38 is not built"), "binary_unavailable")
        self.assertEqual(classify_skip("requires Linux"), "platform_or_backend_scope")
        self.assertEqual(classify_skip("unknown reason"), "unresolved_skip")

    @unittest.skipUnless((OUT / "full-regression-preflight.json").exists(), "Preflight not yet published")
    def test_make_admission_is_actual_expanded_configuration(self):
        result = json.loads((OUT / "full-regression-preflight.json").read_text())
        self.assertTrue(result["preflight"])
        self.assertIn("tests/test_qwen36_sample_radix.exe", result["C_inventory"])
        self.assertIn("-fno-fast-math", result["Make_expanded_configuration"])
        self.assertIn("-ffp-contract=off", result["Make_expanded_configuration"])
        self.assertFalse(result["complete"])
        self.assertEqual(result["steps"][-1]["name"], "Make-dry-run")
        self.assertEqual(result["steps"][-1]["exit_code"], 2)
        self.assertIn("error", result)
        self.assertTrue(all(s["owned_job_closed"] for s in result["steps"]))
        self.assertEqual(result["GPU_jobs"], 0)

    @unittest.skipUnless((OUT / "full-regression-preflight-v2.json").exists(), "Corrected preflight not yet published")
    def test_corrected_preflight_keeps_full_inventory(self):
        old = json.loads((OUT / "full-regression-preflight.json").read_text())
        new = json.loads((OUT / "full-regression-preflight-v2.json").read_text())
        self.assertTrue(new["complete"])
        self.assertEqual(new["C_inventory"], old["C_inventory"])
        self.assertIn("OS=Windows_NT", new["make_command"])
        self.assertTrue(all(s["exit_code"] == 0 and not s["timed_out"] for s in new["steps"]))


if __name__ == "__main__":
    unittest.main()
