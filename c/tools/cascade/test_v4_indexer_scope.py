"""Indexer layout/alias/conditional-plan checks; no native commands."""
import json
import unittest

from analyze_v4_closure import sha, source_units
from freeze_v4_indexer import NAME, INDEXER, COMPRESSOR, layout_record, command_for
from run_regression import ROOT, OUT


class IndexerScopeTests(unittest.TestCase):
    def test_actual_private_layouts_differ_and_are_not_guessed_compatible(self):
        scope = json.loads((OUT / "V4-indexer-scope.json").read_text())
        source = (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8")
        units = source_units(source)
        live = layout_record(source, units[INDEXER + ".o"])
        snapshot = layout_record(source, units["COLI_V4_UNIT_INDEXER_SNAPSHOT.o"])
        for key in ("definition", "definition_sha256", "fields", "field_count"):
            self.assertEqual(live[key], scope["actual_live_layout"][key])
            self.assertEqual(snapshot[key], scope["actual_snapshot_layout"][key])
        self.assertEqual((live["field_count"], snapshot["field_count"]), (10, 7))
        self.assertEqual(live["fields"][7:], ["void *scratch_buf;", "size_t scratch_cap;", "char in_use;"])
        self.assertTrue(scope["same_prefix_does_not_prove_C_type_or_ABI_equivalence"])
        self.assertFalse(scope["layout_size_alignment_or_runtime_failure_measured"])

    def test_snapshot_accessor_alias_is_not_missing_public_name(self):
        scope = json.loads((OUT / "V4-indexer-scope.json").read_text())
        self.assertEqual(scope["snapshot_macro_aliases"][NAME], "snapshot_copy_indexer_values")
        self.assertEqual(len(scope["snapshot_macro_aliases"]), 8)
        self.assertEqual({r["unit"] for r in scope["accessor_definitions"]},
                         {INDEXER, "COLI_V4_UNIT_INDEXER_SNAPSHOT"})
        self.assertEqual(len({r["definition_sha256"] for r in scope["accessor_definitions"]}), 1)
        self.assertEqual(scope["native_commands"], 0)
        self.assertEqual(scope["native_source_changes"], 0)

    def test_conditional_provider_is_source_bound_not_blind_sweep(self):
        scope = json.loads((OUT / "V4-indexer-scope.json").read_text())
        plan = json.loads((OUT / "V4-indexer-closure-plan.json").read_text())
        self.assertEqual(plan["scope_sha256"], sha(OUT / "V4-indexer-scope.json"))
        self.assertEqual(len(scope["lexical_companion_calls"]), 6)
        self.assertTrue(set(scope["lexical_companion_calls"]) <= set(scope["compressor_source_exports"]))
        self.assertEqual(plan["predictions"]["companion_export_admission_whitelist"],
                         scope["compressor_source_exports"])
        self.assertFalse(plan["predictions"]["are_measured_results"])
        self.assertIn("skip companion", plan["stages"][1]["gate"])
        self.assertIn("Any other name is HOLD", plan["stages"][1]["gate"])
        self.assertIn("coli_v4_indexer_reserve", scope["indexer_source_export_upper_bound"])
        self.assertNotIn("coli_v4_indexer_reserve", plan["predictions"]["indexer_project_exports"])

    def test_frozen_commands_preserve_flags_without_native_execution_or_integration(self):
        plan = json.loads((OUT / "V4-indexer-closure-plan.json").read_text())
        probe = json.loads((OUT / "V4-resident-preprocess-plan.json").read_text())
        self.assertEqual(plan["first_command"], command_for(probe["original_provider_command"], INDEXER, "indexer.o"))
        self.assertEqual(plan["conditional_companion_command"],
                         command_for(probe["original_provider_command"], COMPRESSOR, "compressor.o"))
        self.assertEqual(plan["status"], "FROZEN_NOT_EXECUTED")
        self.assertEqual(plan["native_commands_executed_this_freeze"], 0)
        self.assertEqual(plan["limits"]["compile_commands"], 2)
        self.assertEqual(plan["limits"]["nm_commands"], 2)
        for key in ("preprocess_commands", "links", "native_runs", "GPU_jobs",
                    "full_regression_retries", "automatic_retries"):
            self.assertEqual(plan["limits"][key], 0)
        self.assertLessEqual(plan["limits"]["total_wall_s"], 80)
        self.assertFalse(plan["integrated"])
        self.assertIn("not actual link success", plan["scope_limit"])
        self.assertIn("HOLD", plan["G5"])


if __name__ == "__main__":
    unittest.main()
