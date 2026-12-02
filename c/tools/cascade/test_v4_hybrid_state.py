"""Frozen hybrid-state ownership/branch/profile checks, no native commands."""
import json
import unittest

from analyze_v4_closure import sha
from freeze_v4_hybrid_state import FUNCTIONS, STORAGE, DECLARATIONS, profiles
from freeze_v4_engine_config import HYBRID, INDEXER
from preprocess_v4_resident import definition_records
from run_regression import ROOT, OUT


class HybridStateTests(unittest.TestCase):
    def test_complete_real_ownership_group_is_not_just_six_link_names(self):
        scope = json.loads((OUT / "V4-hybrid-state-scope.json").read_text())
        source = (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8")
        self.assertEqual(scope["six_original_unresolved_names"], HYBRID)
        self.assertEqual(scope["required_complete_helper_functions"], FUNCTIONS)
        self.assertEqual(scope["required_external_storage"], STORAGE)
        self.assertEqual(len(FUNCTIONS) + len(STORAGE), 10)
        self.assertEqual([r["declaration"] for r in scope["storage_declarations"]], DECLARATIONS)
        actual = {r["symbol"]: r["definition"] for r in definition_records(source, FUNCTIONS)}
        for record in scope["function_definitions"]:
            self.assertEqual(record["definition"], actual[record["symbol"]])
            self.assertIn(record["symbol"], source.splitlines()[record["source_line"] - 1])
        self.assertIn("g_v4_hyb_skip_n", STORAGE)
        self.assertIn("g_v4_hyb_fill_bw", STORAGE)
        self.assertIn("g_v4_hyb_host_bw", STORAGE)
        self.assertIn("static int g_v4_hot_split_auto;", DECLARATIONS)
        self.assertEqual(scope["native_commands"], 0)

    def test_branch_matrix_is_full_rank_with_inactive_cells_not_executed(self):
        plan = json.loads((OUT / "V4-hybrid-state-qualification-plan.json").read_text())
        cells = plan["build_branch_matrix"]
        self.assertEqual({(r["GPU_TIER"], r["DUAL_EXPERT_LOADER"]) for r in cells},
                         {(0, 0), (0, 1), (1, 0), (1, 1)})
        for i in range(4):
            for j in range(4):
                self.assertEqual(sum(r["coded_row"][i] * r["coded_row"][j] for r in cells),
                                 4 if i == j else 0)
        for row in cells:
            self.assertEqual(row["helper_project_exports"], sorted(FUNCTIONS + STORAGE) if row["GPU_TIER"] else [])
            self.assertEqual(row["native_profile_runs"], 12 if row["GPU_TIER"] else 0)

    def test_profiles_pin_atoi_auto_and_selector_independence_without_resets(self):
        plan = json.loads((OUT / "V4-hybrid-state-qualification-plan.json").read_text())
        rows = plan["fresh_process_profiles"]
        self.assertEqual(rows, profiles())
        self.assertEqual(len(rows), 12)
        self.assertTrue(rows[0]["independent_expected"]["hot_uses_auto"])
        self.assertTrue(rows[1]["independent_expected"]["hot_uses_auto"])
        self.assertFalse(rows[11]["independent_expected"]["hot_uses_auto"])
        self.assertEqual(rows[11]["independent_expected"]["hot_explicit"], 0)
        self.assertEqual(rows[4]["independent_expected"]["hybrid"], 1)  # "-1", not exact "1"
        self.assertEqual(rows[7]["independent_expected"]["resident_dual1"], 1)  # prefix conversion
        self.assertEqual(rows[6]["independent_expected"]["hybrid"], 0)
        pulses = [row["independent_expected"] for row in rows[8:11]]
        self.assertEqual([(r["hybrid"], r["hot_explicit"], r["resident_dual1"]) for r in pulses],
                         [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
        self.assertIn("ULLONG_MAX", plan["storage_vectors"]["unsigned_counters"])
        self.assertIn("no cache-reset seam", " ".join(plan["within_process_actions"]))

    def test_current_seven_and_conditional_one_are_distinct(self):
        scope = json.loads((OUT / "V4-hybrid-state-scope.json").read_text())
        plan = json.loads((OUT / "V4-hybrid-state-qualification-plan.json").read_text())
        engine = json.loads((OUT / "V4-engine-config-summary.json").read_text())
        self.assertEqual(plan["scope_sha256"], sha(OUT / "V4-hybrid-state-scope.json"))
        self.assertEqual(plan["engine_summary_sha256"], sha(OUT / "V4-engine-config-summary.json"))
        self.assertEqual(plan["currently_measured_original_unresolved_union"],
                         engine["remaining_original_symbol_union"])
        self.assertEqual(len(plan["currently_measured_original_unresolved_union"]), 7)
        self.assertEqual(plan["prediction_if_all_gates_pass"]["original_unresolved_union"], [INDEXER])
        self.assertFalse(plan["prediction_if_all_gates_pass"]["is_measured_result"])
        self.assertEqual(scope["opaque_indexer_separate"], INDEXER)
        self.assertIn("dsv4_cuda_expert_group", scope["exclude"])

    def test_freeze_budget_accounting_and_no_integration_or_native_result(self):
        plan = json.loads((OUT / "V4-hybrid-state-qualification-plan.json").read_text())
        self.assertEqual(plan["status"], "FROZEN_NOT_IMPLEMENTED_OR_EXECUTED")
        self.assertEqual(plan["native_commands_executed_this_freeze"], 0)
        self.assertFalse(plan["integrated"])
        self.assertEqual(sum(plan["compile_accounting"].values()), plan["limits"]["compile_commands"])
        self.assertEqual(sum(plan["nm_accounting"].values()), plan["limits"]["nm_commands"])
        self.assertEqual(sum(r["native_profile_runs"] for r in plan["build_branch_matrix"]),
                         plan["limits"]["native_selector_processes"])
        self.assertEqual(plan["limits"]["full_links"], 0)
        self.assertEqual(plan["limits"]["GPU_jobs"], 0)
        self.assertEqual(plan["limits"]["full_regression_retries"], 0)
        self.assertEqual(plan["limits"]["automatic_retries"], 0)
        self.assertLessEqual(plan["limits"]["total_wall_s"], 300)
        self.assertIn("Makefiles", plan["implementation"]["unchanged"])
        self.assertIn("HOLD", plan["G5"])


if __name__ == "__main__":
    unittest.main()
