"""Frozen one-accessor scope/identity/budget tests, with no native execution."""
import json
import unittest

from analyze_v4_closure import sha
from freeze_v4_engine_config import NAME, HYBRID, INDEXER
from preprocess_v4_resident import definition_records
from run_regression import ROOT, OUT


class EngineConfigTests(unittest.TestCase):
    def test_original_body_and_real_header_layout_are_frozen_not_stubbed(self):
        scope = json.loads((OUT / "V4-engine-config-scope.json").read_text())
        source = (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8")
        original = definition_records(source, [NAME])[0]
        self.assertEqual(scope["original_accessor"]["definition"], original["definition"])
        self.assertEqual(scope["original_accessor"]["definition_sha256"], original["definition_sha256"])
        self.assertIn("return engine ? &engine->config : NULL;", original["definition"])
        self.assertEqual(scope["owner"], "COLI_V4_UNIT_RUNTIME")
        self.assertFalse(scope["layout"]["layout_copy_or_guess_allowed"])
        header = (ROOT / scope["layout"]["path"]).read_text(encoding="utf-8")
        self.assertTrue(header.splitlines()[scope["layout"]["struct_line"] - 1].startswith("struct ColiV4Engine {"))
        self.assertEqual(scope["native_source_changes"], 0)
        self.assertEqual(scope["native_commands"], 0)

    def test_eight_observed_symbols_are_not_confused_with_seven_conditional(self):
        scope = json.loads((OUT / "V4-engine-config-scope.json").read_text())
        plan = json.loads((OUT / "V4-engine-config-qualification-plan.json").read_text())
        head = json.loads((OUT / "V4-head-cache-closure-results.json").read_text())
        groups = scope["separate_open_groups"]
        self.assertEqual(groups["hybrid_state"], HYBRID)
        self.assertEqual(groups["opaque_indexer"], [INDEXER])
        remaining = [*groups["hybrid_state"], *groups["opaque_indexer"]]
        self.assertEqual(len(set(remaining)), 7)
        self.assertEqual(set(head["recomputed_original_unresolved_after_object_union"]), {NAME, *remaining})
        self.assertEqual(plan["predicted_original_symbol_union_if_helper_passes"], sorted(remaining))
        self.assertFalse(plan["predictions_are_measured_results"])

    def test_qualification_pins_dependencies_and_requires_real_owner_objects(self):
        plan = json.loads((OUT / "V4-engine-config-qualification-plan.json").read_text())
        self.assertEqual(plan["scope_sha256"], sha(OUT / "V4-engine-config-scope.json"))
        self.assertEqual(plan["head_closure_sha256"], sha(OUT / "V4-head-cache-closure-results.json"))
        self.assertEqual(plan["original_closure_sha256"], sha(OUT / "V4-symbol-closure-analysis.json"))
        self.assertEqual(plan["provider_plan_sha256"], sha(OUT / "V4-resident-preprocess-plan.json"))
        self.assertEqual(plan["implementation"]["allowed_original_input_change"], "c/deepseek_v4.c only")
        self.assertIn("all Makefiles", plan["implementation"]["unchanged"])
        stages = {row["id"]: row["gate"] for row in plan["stages"]}
        self.assertIn("original and candidate RUNTIME separately", stages["S2-owner-objects"])
        self.assertIn("nm project definition names/kinds", stages["S2-owner-objects"])
        self.assertIn("zero undefined symbols", stages["S3-helper-object"])
        self.assertIn("never RUNTIME", stages["S5-behavior"])
        self.assertIn("Snapshot complete engine bytes", stages["S5-behavior"])

    def test_freeze_is_bounded_not_a_native_release_or_integration(self):
        plan = json.loads((OUT / "V4-engine-config-qualification-plan.json").read_text())
        self.assertEqual(plan["status"], "FROZEN_NOT_IMPLEMENTED_OR_EXECUTED")
        self.assertEqual(plan["native_commands_executed_this_freeze"], 0)
        self.assertFalse(plan["integrated"])
        limits = plan["limits"]
        self.assertEqual(limits["compile_commands"], 5)
        self.assertEqual(limits["preprocess_commands"], 3)
        self.assertEqual(limits["nm_commands"], 3)
        self.assertEqual(limits["links"], 1)
        self.assertEqual(limits["native_helper_runs"], 1)
        self.assertEqual(limits["full_links"], 0)
        self.assertEqual(limits["full_regression_retries"], 0)
        self.assertEqual(limits["GPU_jobs"], 0)
        self.assertEqual(limits["automatic_retries"], 0)
        self.assertLessEqual(limits["total_wall_s"], 180)
        self.assertIn("do not rebuild", plan["reuse"])
        self.assertIn("HOLD", plan["G5"])


if __name__ == "__main__":
    unittest.main()
