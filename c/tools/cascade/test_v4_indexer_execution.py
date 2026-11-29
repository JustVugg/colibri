"""Conditional unchanged indexer closure evidence, no repeat native commands."""
import json
import unittest

from analyze_v4_closure import sha, nm_symbols
from run_v4_indexer_closure import companion_admission
from run_regression import OUT


class IndexerExecutionTests(unittest.TestCase):
    def test_conditional_admission_skips_covered_and_rejects_unplanned(self):
        self.assertEqual(companion_admission({"coli_a", "malloc"}, {"coli_a"}, {"coli_b"}), [])
        self.assertEqual(companion_admission({"coli_a", "coli_b"}, {"coli_a"}, {"coli_b"}), ["coli_b"])
        with self.assertRaises(AssertionError):
            companion_admission({"coli_unplanned"}, set(), {"coli_b"})

    def test_stopped_commands_match_frozen_and_never_admit_companion(self):
        r = json.loads((OUT / "V4-indexer-closure-results.json").read_text())
        p = json.loads((OUT / "V4-indexer-closure-plan.json").read_text())
        self.assertFalse(r["complete"])
        self.assertEqual(r["error"]["message"], "Unexpected project exports: indexer")
        self.assertEqual(r["plan_sha256"], sha(OUT / "V4-indexer-closure-plan.json"))
        self.assertEqual(r["steps"][0]["command"], p["first_command"])
        self.assertEqual(r["steps"][1]["command"], p["nm_commands"][0])
        self.assertNotIn("companion_admitted", r)
        self.assertEqual(r["compile_commands"], 1)
        self.assertEqual(r["nm_commands"], 1)
        self.assertEqual(len(r["steps"]), 2)
        self.assertTrue(all(x["exit_code"] == 0 and not x["timed_out"] and x["owned_job_closed"]
                            for x in r["steps"]))
        self.assertLessEqual(r["wall_s"], p["limits"]["total_wall_s"])
        for key in ("preprocess_commands", "links", "native_runs", "GPU_jobs", "full_regression_retries"):
            self.assertEqual(r[key], 0)
        self.assertFalse(r["integrated"])
        self.assertFalse(r["old_negatives_waived"])

    def test_saved_symbols_are_not_relabelled_a_closed_or_admitted_trial(self):
        r = json.loads((OUT / "V4-indexer-closure-results.json").read_text())
        p = json.loads((OUT / "V4-indexer-closure-plan.json").read_text())
        evaluation = json.loads((OUT / "V4-indexer-closure-evaluation.json").read_text())
        self.assertTrue(set(evaluation["measured_new_indexer_project_dependencies"]) <=
                        set(p["predictions"]["companion_export_admission_whitelist"]))
        self.assertEqual(set(r["objects"]["indexer"]["project_definitions"]),
                         set(p["predictions"]["indexer_project_exports"]) - {"coli_v4_indexer_set_count"})
        strong = {parts[0] for line in r["objects"]["indexer"]["nm"].splitlines()
                  if len(parts := line.split()) >= 2 and parts[1] == "T"}
        self.assertEqual(strong, set(r["objects"]["indexer"]["project_definitions"]))
        self.assertNotIn("recomputed_original_project_union", r)
        self.assertFalse(evaluation["companion_admitted"])
        self.assertFalse(evaluation["companion_compiled"])
        self.assertEqual(len(evaluation["candidate_partial_project_union_not_qualified"]), 6)
        self.assertEqual(evaluation["prior_qualified_project_union_retained"], ["coli_v4_indexer_compressed_values"])
        self.assertIn("HOLD", r["G5"])

    def test_source_guard_explains_missed_prediction_without_retry_or_waiver(self):
        evaluation = json.loads((OUT / "V4-indexer-closure-evaluation.json").read_text())
        self.assertEqual(evaluation["raw_negative_sha256"], sha(OUT / "V4-indexer-closure-results.json"))
        self.assertEqual(evaluation["expected_project_export_count"], 12)
        self.assertEqual(evaluation["actual_project_export_count"], 11)
        self.assertIn("#ifdef COLI_VULKAN", evaluation["source_guard_definition"])
        self.assertIn("int coli_v4_indexer_reserve(", evaluation["source_guard_definition"])
        self.assertIn("int coli_v4_indexer_set_count(", evaluation["source_guard_definition"])
        self.assertTrue(evaluation["public_accessor_present"])
        self.assertEqual(evaluation["project_export_collisions"], [])
        self.assertTrue(evaluation["original_objects_unchanged"])
        self.assertTrue(evaluation["all_copied_inputs_unchanged"])
        self.assertEqual(evaluation["new_compile_commands"], 0)
        self.assertEqual(evaluation["new_nm_commands"], 0)
        self.assertFalse(evaluation["old_negative_waived"])


if __name__ == "__main__":
    unittest.main()
