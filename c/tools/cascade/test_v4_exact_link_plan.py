"""Matched exact-object link plan tests; no native calls or temp dependencies."""
import ast
import json
import unittest

from analyze_v4_closure import sha
from freeze_v4_exact_link import commands
from run_regression import OUT, ROOT


class ExactLinkPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((OUT / "V4-exact-object-link-plan.json").read_text())

    def test_exact_commands_use_original_final_host_flags_and_one_shared_test(self):
        p = self.plan
        original = json.loads((OUT / "V4-matched-link-plan.json").read_text())
        compile_command, a, b = commands(original["original_link_command"],
                                          p["original_objects"], p["provider_objects"])
        self.assertEqual(p["compile_command"], compile_command)
        self.assertEqual(p["arms"][0]["command"], a)
        self.assertEqual(p["arms"][1]["command"], b)
        self.assertNotIn("-include", compile_command)
        self.assertIn("-DCOLI_V4_TEST_HOOKS", compile_command)
        self.assertEqual(compile_command.count("tests/test_deepseek_v4.c"), 1)
        for arm in (a, b):
            self.assertEqual(arm.count("common-test.o"), 1)
            self.assertNotIn("tests/test_deepseek_v4.c", arm)
        b_without_providers = [v for v in b if v not in p["provider_objects"]]
        b_without_providers[b_without_providers.index("B-provider.exe")] = "A-original.exe"
        self.assertEqual(a, b_without_providers)
        self.assertEqual(a[-5:], ["-pthread", "-lm", "-fopenmp", "-static", "-lpsapi"])

    def test_objects_are_exactly_original18_plus_six_qualified_providers(self):
        p = self.plan
        base = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        self.assertEqual(len(p["objects"]), 24)
        self.assertEqual(len(p["provider_objects"]), 6)
        self.assertEqual([r["sha256"] for r in p["objects"][:18]],
                         [r["sha256"] for r in base["object_rows"]])
        self.assertEqual(len({r["copy_as"] for r in p["objects"]}), 24)
        summary = json.loads((OUT / "V4-indexer-continuation-summary.json").read_text())
        self.assertEqual(p["objects"][-2]["sha256"], summary["indexer_object_sha256"])
        self.assertEqual(p["objects"][-1]["sha256"], summary["compressor_object_sha256"])
        self.assertEqual(p["arms"][0]["expected_project_undefined"],
                         base["object_project_symbols_unresolved"])
        self.assertEqual(len(p["arms"][0]["expected_project_undefined"]), 11)

    def test_evidence_and_failure_seals_are_current_and_results_not_invented(self):
        p = self.plan
        for name, digest in p["evidence_sha256"].items():
            self.assertEqual(sha(OUT / name), digest, name)
        base = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        original_inputs = {**base["native_input_seals"], **base["source_seals"]}
        self.assertEqual(p["test_source_sha256"], original_inputs["tests/test_deepseek_v4.c"])
        self.assertEqual(p["status"], "FROZEN_NOT_EXECUTED")
        self.assertFalse(p["predictions_are_measured_results"])
        self.assertFalse(p["old_negative_waived"])
        self.assertFalse(p["integrated"])
        old = json.loads((OUT / "V4-indexer-closure-results.json").read_text())
        self.assertFalse(old["complete"])
        self.assertIn("A mismatch", p["stop"])
        self.assertIn("S3 only after exact expected A failure", p["execution_order"])
        self.assertIn("strong all-symbol duplicates are HOLD", " ".join(p["precommand_gates"]))

    def test_freeze_has_no_native_execution_and_future_budget_is_bounded(self):
        p = self.plan
        self.assertEqual(p["native_commands_this_freeze"], 0)
        self.assertEqual(p["limits"]["test_compilations"], 1)
        self.assertEqual(p["limits"]["nm_commands"], 1)
        self.assertEqual(p["limits"]["link_commands"], 2)
        self.assertLessEqual(p["limits"]["total_wall_s"], 125)
        for key in ("provider_rebuilds", "preprocess_commands", "native_runs",
                    "GPU_jobs", "full_regression_retries", "automatic_retries"):
            self.assertEqual(p["limits"][key], 0)
        tree = ast.parse((ROOT / "c/tools/cascade/freeze_v4_exact_link.py").read_text())
        modules = [node.names[0].name for node in ast.walk(tree) if isinstance(node, ast.Import)]
        self.assertNotIn("subprocess", modules)
        self.assertEqual(p["native_regression_inventory_execution_credit"], 0)
        self.assertIn("HOLD", p["G5"])


if __name__ == "__main__":
    unittest.main()
