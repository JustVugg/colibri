"""Private helper execution evidence; no repeat builds or native runs."""
import json
import unittest

from qualify_v4_helper import candidate_files, pp_tokens, OBJ
from preprocess_v4_resident import definition_records
from continue_v4_helper import external_functions
from run_regression import OUT, ROOT


class HelperExecutionTests(unittest.TestCase):
    def test_private_transformation_moves_only_verbatim_bodies(self):
        authority = json.loads((OUT / "V4-source-authority.json").read_text())
        names = ("deepseek_v4.c", "Makefile", "Makefile.deepseek-v4")
        original = [(ROOT / "c" / n).read_text(encoding="utf-8") for n in names]
        bodies = [r["definition"] for r in authority["original_accessor_definitions"]]
        candidate = candidate_files(*original, bodies)
        self.assertEqual([r["definition"] for r in definition_records(candidate[0],
                         ["coli_v4_layer_gpu", "coli_v4_layer_gpu_set"])], bodies)
        self.assertEqual(candidate[1].count("$(V4_LAYER_GPU_TEST_OBJ)"), 2)
        self.assertIn("$(TEST_UNIT_OBJS) $(V4_LAYER_GPU_TEST_OBJ): %.o:", candidate[2])
        self.assertEqual(original[2].split("V4_OBJS =", 1)[1].splitlines()[0],
                         candidate[2].split("V4_OBJS =", 1)[1].splitlines()[0])
        self.assertIn(OBJ, candidate[2])

    def test_preprocessor_comparison_preserves_literals(self):
        self.assertEqual(pp_tokens('# 1 "x.c"\nint x = 1;'), pp_tokens("int x=1;"))
        self.assertNotEqual(pp_tokens('f("a b");'), pp_tokens('f("ab");'))
        self.assertNotEqual(pp_tokens("f('a');"), pp_tokens("f('b');"))

    def test_executed_receipt_matches_frozen_limits_and_separate_scope(self):
        result = json.loads((OUT / "V4-helper-continuation-results.json").read_text())
        original = json.loads((OUT / "V4-helper-qualification-results.json").read_text())
        self.assertFalse(original["complete"])
        self.assertEqual(original["error"]["message"], "Extra helper exports")
        self.assertEqual(original["compilations"], 0)
        self.assertEqual(original["preprocess_commands"], 2)
        self.assertTrue(result["complete"], result.get("error"))
        self.assertTrue(all(result["stages"].values()))
        self.assertEqual(len(result["stages"]), 6)
        self.assertEqual(result["preprocess_commands"], 0)
        self.assertEqual(result["compilations"], 3)
        self.assertEqual(result["links"], 1)
        self.assertEqual(result["native_helper_runs"], 1)
        self.assertEqual(result["fake_make_commands"], 4)
        self.assertEqual(result["GPU_jobs"], 0)
        self.assertEqual(result["full_regression_retries"], 0)
        self.assertFalse(result["old_negatives_waived"])
        self.assertTrue(all(r["exit_code"] == 0 and not r["timed_out"] and r["owned_job_closed"]
                            for r in result["steps"]))
        self.assertLessEqual(result["wall_s"], 180)
        self.assertIn("PRIVATE_ONLY", result["decision"])
        self.assertIn("HOLD", result["G5"])

    def test_helper_actual_symbols_behavior_and_retained_ownership(self):
        result = json.loads((OUT / "V4-helper-continuation-results.json").read_text())
        self.assertEqual(result["helper_preprocessed_exports"],
                         ["coli_v4_layer_gpu", "coli_v4_layer_gpu_set"])
        self.assertIn("coli_v4_layer_load", result["resident_exports"])
        self.assertIn("coli_v4_layer_free", result["resident_exports"])
        self.assertTrue(result["original_objects_unchanged"])
        self.assertEqual(result["fake_make_compile_counts"], [1, 1, 2, 3])
        self.assertEqual(result["parent_helper_request_and_link_occurrences"], 2)
        self.assertGreater(result["behavior"]["checks"], 10000)
        self.assertTrue(result["behavior"]["matched"])
        self.assertEqual(result["behavior"]["GPU_calls"], 0)

    def test_multiline_static_header_is_not_an_external_export(self):
        text = ('static inline __attribute__((noreturn))\n'
                'void coli_header(void) { for (;;) {} }\n'
                'void *coli_real(void *x) { return x; }\n')
        self.assertEqual(external_functions(text), ({"coli_real"}, {"coli_header"}))
        result = json.loads((OUT / "V4-helper-continuation-results.json").read_text())
        self.assertEqual(result["excluded_static_header_definition"], ["coli_load_fail"])

    def test_continuation_preserves_original_negative_and_uses_unused_stages_only(self):
        from analyze_v4_closure import sha
        result = json.loads((OUT / "V4-helper-continuation-results.json").read_text())
        plan = json.loads((OUT / "V4-helper-continuation-plan.json").read_text())
        self.assertEqual(result["original_negative_sha256"], sha(OUT / "V4-helper-qualification-results.json"))
        self.assertEqual(result["plan_sha256"], sha(OUT / "V4-helper-continuation-plan.json"))
        self.assertEqual(plan["limits"]["preprocess_commands"], 0)
        self.assertEqual(plan["limits"]["automatic_retries"], 0)
        self.assertIn("split-line static inline", plan["justification"])
        self.assertLessEqual(result["wall_s"], plan["limits"]["total_wall_s"])

    def test_summary_is_private_helper_credit_not_full_regression_or_promotion(self):
        from analyze_v4_closure import sha, nm_symbols
        result = json.loads((OUT / "V4-helper-summary.json").read_text())
        self.assertEqual(result["private_candidate_patch_sha256"],
                         sha(OUT / "V4-helper-private-candidate.patch"))
        definitions, undefined = nm_symbols(result["helper_nm"])
        self.assertEqual(definitions, {"coli_v4_layer_gpu", "coli_v4_layer_gpu_set"})
        self.assertEqual(undefined, {"__mingw_snprintf", "strcmp"})
        self.assertEqual(len(result["remaining_original_unresolved_names"]), 9)
        self.assertEqual(result["native_regression_execution_credit"], 0)
        self.assertTrue(result["original_checker_HOLD_retained"])
        self.assertFalse(result["reviewed_integration"])
        self.assertFalse(result["repository_native_source_changed"])
        self.assertFalse(result["default_changed"])
        self.assertFalse(result["installed_changed"])


if __name__ == "__main__":
    unittest.main()
