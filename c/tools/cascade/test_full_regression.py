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

    def test_configured_timeout_and_all_statuses_remain_visible(self):
        raw = json.loads((OUT / "full-regression-results.json").read_text())
        summary = json.loads((OUT / "full-regression-summary.json").read_text())
        self.assertFalse(raw["complete"])
        self.assertFalse(raw["configured_successful"])
        build = next(s for s in raw["steps"] if s["name"] == "build-full-C")
        self.assertTrue(build["timed_out"])
        # Windows Job closure can yield exit0: timeout, not exit alone, controls admission.
        self.assertEqual(build["exit_code"], 0)
        self.assertFalse(raw["C_build_complete"])
        self.assertEqual(raw["C_tests"], [])
        self.assertEqual(summary["C_executed"], 0)
        self.assertTrue(raw["python_discovery_complete"])
        self.assertEqual(raw["mandatory_methods_not_passed"], [])
        for status, count in raw["python_counts"].items():
            self.assertEqual(count, sum(r["status"] == status for r in raw["python_outcomes"]))
        self.assertEqual(sum(summary["Python_skip_classes"].values()), raw["python_counts"]["skip"])
        self.assertIn("HOLD", summary["G5"])
        self.assertFalse(summary["old_negatives_waived"])

    def test_narrow_repair_keeps_compiler_header_invalidation(self):
        result = json.loads((OUT / "dependency-repair-results.json").read_text())
        self.assertTrue(result["complete"])
        self.assertEqual(len(result["dependency_checks"]), 2)
        self.assertTrue(all(s["exit_code"] == s["expected_exit_code"] and s["owned_job_closed"]
                            for s in result["steps"]))
        self.assertTrue(all(c["current_before"] and c["header_change_requires_rebuild"]
                            and c["compiler_generated_header_path"].endswith("qwen36_sample.h")
                            for c in result["dependency_checks"]))
        self.assertFalse(result["old_negatives_waived"])
        self.assertIn("HOLD", result["G5"])

    def test_cache_availability_is_not_passed_coverage(self):
        result = json.loads((OUT / "full-regression-cache-inventory.json").read_text())
        self.assertEqual(result["available_entries"], sum(r["available"] for r in result["artifacts"]))
        self.assertEqual(result["available_with_depfile"],
                         sum(r["available"] and r["depfile_available"] for r in result["artifacts"]))
        self.assertTrue(all(not r["passed_credit"] for r in result["artifacts"]))
        self.assertEqual(result["native_test_processes_started"], 0)


if __name__ == "__main__":
    unittest.main()
