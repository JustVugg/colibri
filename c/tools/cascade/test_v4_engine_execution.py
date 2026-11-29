"""Engine-config private qualification evidence; never rebuild/re-execute."""
import json
import unittest

from analyze_v4_closure import sha, nm_symbols
from freeze_v4_engine_config import NAME
from preprocess_v4_resident import definition_records
from qualify_v4_engine_config import split_source, symbol_table
from run_regression import ROOT, OUT


class EngineExecutionTests(unittest.TestCase):
    def test_split_is_single_verbatim_definition_in_shared_owner_region(self):
        source = (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8")
        scope = json.loads((OUT / "V4-engine-config-scope.json").read_text())
        body = scope["original_accessor"]["definition"]
        changed = split_source(source, body)
        self.assertEqual(definition_records(changed, [NAME])[0]["definition"], body)
        self.assertEqual(changed.count(body), 1)
        self.assertIn("defined(COLI_V4_UNIT_RUNTIME) || defined(COLI_V4_UNIT_ENGINE_CONFIG_HELPER)", changed)
        with self.assertRaises(AssertionError):
            split_source(source + "\n" + body, body)

    def test_owner_symbol_comparison_ignores_addresses_but_not_kind(self):
        self.assertEqual(symbol_table("coli_x T 0 \ncoli_y U\n"),
                         symbol_table("coli_x T 80 \ncoli_y U\n"))
        self.assertNotEqual(symbol_table("coli_x T 0\n"), symbol_table("coli_x U\n"))

    def test_executed_budgets_and_raw_outcomes(self):
        result = json.loads((OUT / "V4-engine-config-qualification-results.json").read_text())
        self.assertTrue(result["complete"], result.get("error"))
        self.assertEqual(result["plan_sha256"], sha(OUT / "V4-engine-config-qualification-plan.json"))
        self.assertEqual(result["preprocess_commands"], 3)
        self.assertEqual(result["compile_commands"], 5)
        self.assertEqual(result["nm_commands"], 3)
        self.assertEqual(result["links"], 1)
        self.assertEqual(result["native_helper_runs"], 1)
        self.assertEqual(len(result["steps"]), 13)
        self.assertTrue(all(r["exit_code"] == 0 and not r["timed_out"] and r["owned_job_closed"]
                            for r in result["steps"]))
        self.assertLessEqual(result["wall_s"], 180)
        self.assertTrue(all(result["stages"].values()))
        self.assertEqual(len(result["stages"]), 6)
        self.assertEqual(result["full_links"], 0)
        self.assertEqual(result["GPU_jobs"], 0)
        self.assertEqual(result["full_regression_retries"], 0)

    def test_actual_owner_helper_behavior_and_union_boundaries(self):
        result = json.loads((OUT / "V4-engine-config-qualification-results.json").read_text())
        self.assertEqual(symbol_table(result["original_runtime_nm"]), symbol_table(result["candidate_runtime_nm"]))
        self.assertEqual(nm_symbols(result["helper_nm"]), ({NAME}, set()))
        self.assertTrue(result["behavior"]["matched"])
        self.assertGreater(result["behavior"]["checks"], 0)
        self.assertLessEqual(result["behavior"]["fixture_heap_bytes"], 67108864)
        self.assertEqual(len(result["recomputed_original_unresolved_after_object_union"]), 7)
        self.assertNotIn(NAME, result["recomputed_original_unresolved_after_object_union"])
        self.assertTrue(result["original_objects_unchanged"])
        self.assertTrue(result["all_other_original_inputs_unchanged"])
        self.assertFalse(result["integrated"])
        self.assertFalse(result["old_negatives_waived"])
        self.assertIn("HOLD", result["G5"])

    def test_summary_preserves_full_owner_sets_and_union_excludes_controls(self):
        result = json.loads((OUT / "V4-engine-config-qualification-results.json").read_text())
        summary = json.loads((OUT / "V4-engine-config-summary.json").read_text())
        self.assertEqual(summary["result_sha256"], sha(OUT / "V4-engine-config-qualification-results.json"))
        self.assertEqual(summary["private_patch_sha256"], sha(OUT / "V4-engine-config-private-candidate.patch"))
        self.assertEqual(nm_symbols(result["original_runtime_nm"]), nm_symbols(result["candidate_runtime_nm"]))
        old = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        head = json.loads((OUT / "V4-head-cache-closure-results.json").read_text())
        layer = json.loads((OUT / "V4-helper-summary.json").read_text())
        defined = set().union(*(set(row["definitions"]) for row in old["object_rows"]))
        required = set().union(*(set(row["undefined"]) for row in old["object_rows"]))
        for text in (head["nm_stdout"], layer["helper_nm"], result["helper_nm"]):
            d, u = nm_symbols(text)
            defined.update(d)
            required.update(u)
        remaining = sorted(s for s in required - defined if s.startswith(("coli_", "g_v4_")))
        self.assertEqual(summary["remaining_original_symbol_union"], remaining)
        link = next(row for row in result["steps"] if row["family"] == "link")
        self.assertNotIn("runtime.o", link["command"])
        self.assertEqual(summary["native_regression_inventory_execution_credit"], 0)
        self.assertFalse(summary["repository_native_source_changed"])
        self.assertFalse(summary["integrated"])


if __name__ == "__main__":
    unittest.main()
