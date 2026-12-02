"""Corrected cached admission and unused-stage evidence; no native rerun."""
import json
import unittest

from analyze_v4_closure import sha, nm_symbols
from continue_v4_indexer_closure import corrected_exports
from run_regression import ROOT, OUT


class IndexerContinuationTests(unittest.TestCase):
    def test_corrected_exports_are_source_guard_derived_not_a_relaxed_count(self):
        source = (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8")
        evaluation = json.loads((OUT / "V4-indexer-closure-evaluation.json").read_text())
        exports = corrected_exports(source, evaluation["source_guard_definition"])
        raw = json.loads((OUT / "V4-indexer-closure-results.json").read_text())
        self.assertEqual(exports, raw["objects"]["indexer"]["project_definitions"])
        self.assertEqual(len(exports), 11)
        self.assertNotIn("coli_v4_indexer_set_count", exports)
        self.assertNotIn("coli_v4_indexer_reserve", exports)
        with self.assertRaises(AssertionError):
            corrected_exports(source, "#ifdef COLI_VULKAN\nint invented(void) {}\n#endif")

    def test_original_negative_is_immutable_and_indexer_commands_are_not_repeated(self):
        result = json.loads((OUT / "V4-indexer-continuation-results.json").read_text())
        plan = json.loads((OUT / "V4-indexer-continuation-plan.json").read_text())
        original = json.loads((OUT / "V4-indexer-closure-results.json").read_text())
        self.assertFalse(original["complete"])
        self.assertEqual(original["error"]["message"], "Unexpected project exports: indexer")
        self.assertEqual(plan["raw_negative_sha256"], sha(OUT / "V4-indexer-closure-results.json"))
        self.assertEqual(result["raw_negative_sha256"], plan["raw_negative_sha256"])
        self.assertEqual(result["plan_sha256"], sha(OUT / "V4-indexer-continuation-plan.json"))
        self.assertEqual(result["indexer_rebuilds"], 0)
        self.assertEqual(result["indexer_nm_reruns"], 0)
        self.assertEqual([s["command"] for s in result["steps"]], [plan["command"], plan["nm_command"]])
        self.assertTrue(result["raw_negative_unchanged"])
        self.assertFalse(result["old_negative_waived"])

    def test_admitted_companion_result_within_budget_not_full_link(self):
        result = json.loads((OUT / "V4-indexer-continuation-results.json").read_text())
        plan = json.loads((OUT / "V4-indexer-continuation-plan.json").read_text())
        self.assertTrue(result["complete"], result.get("error"))
        self.assertTrue(result["companion_admitted"])
        self.assertEqual(result["compile_commands"], 1)
        self.assertEqual(result["nm_commands"], 1)
        self.assertEqual(len(result["steps"]), 2)
        self.assertTrue(all(s["exit_code"] == 0 and not s["timed_out"] and s["owned_job_closed"]
                            for s in result["steps"]))
        self.assertLessEqual(result["wall_s"], plan["limits"]["total_wall_s"])
        self.assertEqual(result["recomputed_project_union"], [])
        self.assertEqual(result["compressor_project_exports"], plan["expected_compressor_project_exports"])
        self.assertTrue(set(result["measured_admission_names"]) <= set(plan["companion_export_whitelist"]))
        self.assertTrue(result["all_copied_inputs_unchanged"])
        self.assertTrue(result["original_objects_unchanged"])
        self.assertTrue(result["reused_indexer_object_unchanged"])
        for key in ("links", "native_runs", "GPU_jobs", "full_regression_retries"):
            self.assertEqual(result[key], 0)
        self.assertFalse(result["integrated"])
        self.assertIn("HOLD", result["G5"])

    def test_summary_retains_failure_and_counts_only_unused_commands(self):
        summary = json.loads((OUT / "V4-indexer-continuation-summary.json").read_text())
        self.assertEqual(summary["result_sha256"], sha(OUT / "V4-indexer-continuation-results.json"))
        self.assertEqual(summary["recomputed_project_symbol_union"], [])
        self.assertTrue(summary["original_export_prediction_HOLD_retained"])
        self.assertTrue(summary["raw_negative_unchanged"])
        self.assertEqual(summary["corrected_source_derived_indexer_export_count"], 11)
        self.assertEqual(summary["new_compile_commands"], 1)
        self.assertEqual(summary["new_nm_commands"], 1)
        self.assertEqual(summary["indexer_rebuilds"], 0)
        self.assertEqual(summary["indexer_nm_reruns"], 0)
        self.assertEqual(summary["native_regression_inventory_execution_credit"], 0)
        self.assertFalse(summary["integrated"])
        self.assertFalse(summary["installed_changed"])
        self.assertFalse(summary["old_negative_waived"])
        self.assertIn("no actual link", summary["scope"])


if __name__ == "__main__":
    unittest.main()
