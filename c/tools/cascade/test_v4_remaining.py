"""Nine-name partition and next object-only plan, with no native execution."""
import json
import unittest

from analyze_v4_closure import sha
from run_regression import ROOT, OUT


class RemainingTests(unittest.TestCase):
    def test_partition_is_exact_disjoint_nine_names_with_real_definitions(self):
        review = json.loads((OUT / "V4-remaining-partition.json").read_text())
        old = json.loads((OUT / "V4-helper-summary.json").read_text())
        names = [name for row in review["partition"] for name in row["original_missing_names"]]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), set(old["remaining_original_unresolved_names"]))
        self.assertEqual([len(row["original_missing_names"]) for row in review["partition"]], [6, 1, 1, 1])
        source = (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8")
        for row in review["partition"]:
            for definition in row["functions"]:
                self.assertIn(definition["definition"], source)
                self.assertIn(definition["symbol"], source.splitlines()[definition["source_line"] - 1])
        self.assertEqual(review["native_commands"], 0)
        self.assertFalse(review["integrated"])

    def test_review_does_not_promote_private_gate_or_invent_source_glob_inventory(self):
        review = json.loads((OUT / "V4-remaining-partition.json").read_text())
        self.assertIn("INTEGRATION_HOLD", review["review_disposition"])
        blockers = [r for r in review["review_findings"] if r["severity"] == "integration_blocker"]
        self.assertEqual([r["id"] for r in blockers], ["V4-REVIEW-001", "V4-REVIEW-002"])
        self.assertIn("does not auto-register", blockers[0]["finding"])
        self.assertIn("reference-only", blockers[0]["finding"])
        self.assertIn("$(V4_TEST_LINK_OBJS)", blockers[1]["evidence"])
        self.assertNotIn("$(V4_LAYER_GPU_TEST_OBJ)", blockers[1]["evidence"])
        self.assertTrue(any(r["severity"] == "qualification_boundary" for r in review["review_findings"]))

    def test_head_unit_prediction_is_from_actual_sealed_st_definitions(self):
        review = json.loads((OUT / "V4-remaining-partition.json").read_text())
        closure = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        prediction = review["head_cache_prediction"]
        st = next(row for row in closure["object_rows"] if row["path"] == "COLI_V4_UNIT_ST.o")
        self.assertFalse(prediction["is_measured_object_closure"])
        self.assertEqual(len(prediction["exports"]), 5)
        for symbol, providers in prediction["sealed_providers"].items():
            self.assertIn(symbol, st["definitions"])
            self.assertEqual(providers, ["COLI_V4_UNIT_ST.o"])
        supplied = set().union(*(set(row["definitions"]) for row in closure["object_rows"]))
        self.assertFalse(supplied & set(prediction["exports"]))

    def test_next_plan_is_one_unchanged_object_not_full_link_retry(self):
        plan = json.loads((OUT / "V4-head-cache-closure-plan.json").read_text())
        original = json.loads((OUT / "V4-resident-preprocess-plan.json").read_text())
        self.assertEqual(plan["review_partition_sha256"], sha(OUT / "V4-remaining-partition.json"))
        self.assertEqual(plan["status"], "FROZEN_NOT_EXECUTED")
        changes = [(a, b) for a, b in zip(original["original_provider_command"], plan["command"]) if a != b]
        self.assertEqual(len(changes), 3)
        self.assertIn("-c", plan["command"])
        self.assertIn("-DCOLI_V4_UNIT_HEAD_CACHE", plan["command"])
        self.assertIn("-DCOLI_V4_GPU_TIER", plan["command"])
        self.assertEqual(plan["limits"]["compile_commands"], 1)
        self.assertEqual(plan["limits"]["nm_commands"], 1)
        self.assertEqual(plan["limits"]["links"], 0)
        self.assertEqual(plan["limits"]["native_runs"], 0)
        self.assertEqual(plan["limits"]["full_regression_retries"], 0)
        self.assertEqual(plan["limits"]["automatic_retries"], 0)
        self.assertLessEqual(plan["limits"]["total_wall_s"], 45)
        self.assertEqual(len(plan["oracles"]["recomputed_original_unresolved_after_object_union_expected"]), 8)
        self.assertIn("No actual link", plan["oracles"]["do_not_claim"])
        self.assertIn("HOLD", plan["G5"])

    def test_head_execution_respects_exact_commands_and_preserves_scope(self):
        result = json.loads((OUT / "V4-head-cache-closure-results.json").read_text())
        plan = json.loads((OUT / "V4-head-cache-closure-plan.json").read_text())
        self.assertTrue(result["complete"], result.get("error"))
        self.assertEqual(result["plan_sha256"], sha(OUT / "V4-head-cache-closure-plan.json"))
        self.assertEqual([r["command"] for r in result["steps"]], [plan["command"], plan["nm_command"]])
        self.assertEqual(result["compile_commands"], 1)
        self.assertEqual(result["nm_commands"], 1)
        self.assertEqual(result["links"], 0)
        self.assertEqual(result["native_runs"], 0)
        self.assertEqual(result["preprocess_commands"], 0)
        self.assertEqual(result["GPU_jobs"], 0)
        self.assertEqual(result["full_regression_retries"], 0)
        self.assertLessEqual(result["wall_s"], plan["limits"]["total_wall_s"])
        self.assertTrue(all(r["exit_code"] == 0 and not r["timed_out"] and r["owned_job_closed"]
                            for r in result["steps"]))
        self.assertFalse(result["old_negatives_waived"])
        self.assertFalse(result["integrated"])
        self.assertTrue(result["all_copied_inputs_unchanged"])
        self.assertTrue(result["original_objects_unchanged"])

    def test_measured_head_symbols_match_frozen_prediction_and_st_provider(self):
        from analyze_v4_closure import nm_symbols
        result = json.loads((OUT / "V4-head-cache-closure-results.json").read_text())
        plan = json.loads((OUT / "V4-head-cache-closure-plan.json").read_text())
        defined, required = nm_symbols(result["nm_stdout"])
        self.assertEqual(sorted(s for s in defined if s.startswith(("coli_", "g_v4_"))),
                         plan["oracles"]["strong_project_definitions_exact"])
        self.assertEqual(sorted(s for s in required if s.startswith(("coli_", "g_v4_"))),
                         plan["oracles"]["project_undefined_exact"])
        self.assertEqual(result["project_export_collisions"], [])
        self.assertEqual(result["project_undefined_sealed_providers"],
                         plan["oracles"]["project_undefined_covered_by_retained"])
        self.assertIn("malloc", result["nonproject_undefined_not_link_verified"])

    def test_eight_name_union_recomputes_without_claiming_actual_link(self):
        from analyze_v4_closure import nm_symbols
        result = json.loads((OUT / "V4-head-cache-closure-results.json").read_text())
        original = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        helper = json.loads((OUT / "V4-helper-summary.json").read_text())
        defined = set().union(*(set(row["definitions"]) for row in original["object_rows"]))
        required = set().union(*(set(row["undefined"]) for row in original["object_rows"]))
        for symbols in (result["nm_stdout"], helper["helper_nm"]):
            d, u = nm_symbols(symbols)
            defined.update(d)
            required.update(u)
        remaining = sorted(s for s in required - defined if s.startswith(("coli_", "g_v4_")))
        self.assertEqual(result["recomputed_original_unresolved_after_object_union"], remaining)
        self.assertEqual(len(remaining), 8)
        self.assertNotIn("coli_v4_head_cache_load", remaining)
        self.assertIn("no actual link", result["scope"])
        self.assertIn("HOLD", result["G5"])


if __name__ == "__main__":
    unittest.main()
