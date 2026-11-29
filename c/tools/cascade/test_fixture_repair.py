"""Evidence/ABI gates; these do not stand in for generated-model G5 coverage."""
import json
import sys
import unittest
from run_regression import OUT


class FixtureRepairTests(unittest.TestCase):
    def test_repair_is_clean_under_hostile_environment(self):
        result = json.loads((OUT / "fixture-repair-results.json").read_text())
        self.assertTrue(result["complete"])
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["tests_run"], 28)
        self.assertEqual(result["counts"], {"pass": 28, "skip": 0, "failure": 0,
                                          "error": 0, "subtest_failure": 0})
        self.assertEqual(result["hostile_environment"]["COLI_NO_OMP_TUNE"], "1")
        self.assertEqual(result["hostile_environment"]["OMP_NUM_THREADS"], "2")
        self.assertTrue(result["owned_job_closed"])
        self.assertFalse(result["production_changes"])
        self.assertFalse(result["old_negatives_waived"])
        self.assertIn("HOLD", result["G5"])

    def test_original_bad_ABI_failure_is_preserved(self):
        result = json.loads((OUT / "qwen-fixture-build.json").read_text())
        self.assertFalse(result["complete"])
        self.assertEqual(result["steps"][-1]["name"], "resolve-binary-dependencies")
        self.assertEqual(result["steps"][-1]["exit_code"], 1)
        self.assertNotIn("install-private-pinned-wheels", [s["name"] for s in result["steps"]])
        self.assertEqual(result["GPU_model_starts"], 0)

    def test_successor_changes_ABI_without_replacing_previous_plan(self):
        original = json.loads((OUT / "qwen-fixture-plan.json").read_text())
        successor = json.loads((OUT / "qwen-fixture-plan-v2.json").read_text())
        self.assertIn("cp313-cp313-win_amd64", original["dependencies"]["torch"])
        self.assertIn("cp314-cp314-win_amd64", successor["dependencies"]["torch"])
        self.assertNotEqual(original["id"], successor["id"])
        self.assertIn("stopped", successor["supersedes_setup_only"])
        self.assertFalse(successor["budget"]["automatic_retry"])


if __name__ == "__main__":
    unittest.main()
