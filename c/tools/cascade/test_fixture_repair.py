"""Evidence/ABI gates; these do not stand in for generated-model G5 coverage."""
import json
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

    def test_generated_reference_and_all_resolved_artifacts_are_pinned(self):
        original = json.loads((OUT / "qwen-fixture-build-v2.json").read_text())
        self.assertFalse(original["complete"])
        self.assertEqual(original["error"]["type"], "UnicodeDecodeError")
        result = json.loads((OUT / "qwen-fixture-build-v3.json").read_text())
        self.assertTrue(result["complete"])
        self.assertEqual(result["python_tag"], "cp314")
        self.assertEqual(result["reference_positions"], 21)
        self.assertEqual(result["resolved_wheel_bytes"],
                         sum(p["bytes"] for p in result["resolved_packages"]))
        self.assertLessEqual(result["resolved_wheel_bytes"], 500 * 1024 * 1024)
        self.assertLessEqual(result["private_environment_bytes"], 2 * 1024**3)
        torch = next(p for p in result["resolved_packages"] if p["name"] == "torch")
        self.assertEqual(torch["version"], "2.9.1+cpu")
        self.assertTrue(all(len(p["sha256"]) == 64 for p in result["resolved_packages"]))
        self.assertTrue(all(s["exit_code"] == 0 and s["owned_job_closed"] for s in result["steps"]))
        self.assertNotIn("create-private-venv", [s["name"] for s in result["steps"]])
        self.assertNotIn("resolve-binary-dependencies", [s["name"] for s in result["steps"]])
        self.assertIn("qwen36_tiny_v128/ref_full.json", result["fixture_files"])
        self.assertIn("qwen36_tiny_v128_c/model-globals.safetensors", result["fixture_files"])
        self.assertFalse(result["installed_changes"])
        self.assertEqual(result["GPU_model_starts"], 0)

    @unittest.skipUnless((OUT / "fixture-stage-summary.json").exists(), "Mandatory block not yet summarized")
    def test_mandatory_block_outcomes_are_not_automatic_G5_credit(self):
        result = json.loads((OUT / "qwen-mandatory-results.json").read_text())
        self.assertIn("HOLD", result["G5"])
        self.assertFalse(result["promoted"])
        self.assertFalse(result["installed_changes"])
        self.assertEqual(result["GPU_jobs"], 0)
        self.assertTrue(all(s["owned_job_closed"] for s in result["steps"]))
        for arm in result["arms"]:
            for status, count in arm.get("counts", {}).items():
                self.assertEqual(count, sum(r["status"] == status for r in arm["outcomes"]))
        if result["complete"]:
            self.assertEqual([r["selector"] for r in result["arms"]], [None, "1"])
            for arm in result["arms"]:
                self.assertGreater(arm["counts"]["pass"], 0)
                self.assertTrue(all(arm["counts"][s] == 0 for s in
                                    ("skip", "failure", "error", "subtest_failure")))
        else:
            self.assertIn("error", result)

    @unittest.skipUnless((OUT / "fixture-stage-summary.json").exists(), "Enabled continuation not yet summarized")
    def test_enabled_continuation_does_not_waive_capability_skip(self):
        enabled = json.loads((OUT / "qwen-enabled-results.json").read_text())
        prior = json.loads((OUT / "qwen-mandatory-results.json").read_text())
        self.assertFalse(prior["complete"])
        self.assertEqual(prior["arms"][0]["counts"]["skip"], 1)
        self.assertTrue(enabled["complete"])
        self.assertEqual(enabled["tests_run"], 78)
        self.assertEqual(enabled["counts"], {"pass": 78, "skip": 0, "failure": 0,
                                           "error": 0, "subtest_failure": 0})
        self.assertEqual(enabled["host_sha256"], prior["host_sha256"])
        names = sorted(r["id"] for r in prior["arms"][0]["outcomes"] if r["status"] == "pass")
        self.assertEqual(sorted(r["id"] for r in enabled["outcomes"]), names)
        self.assertIn("No midway-restoration", enabled["excluded_capability"]["credit"])
        self.assertIn("HOLD", enabled["G5"])
        self.assertTrue(enabled["owned_job_closed"])


if __name__ == "__main__":
    unittest.main()
