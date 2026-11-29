"""Symbol/source-frontier tests. No compilation, linking or workload execution."""
import json
import unittest

from analyze_v4_closure import nm_symbols, sha, source_exports, source_frontier, source_units, strip_literals
from run_regression import OUT, ROOT


class V4ClosureTests(unittest.TestCase):
    def test_nm_distinguishes_definitions_and_weak_undefined(self):
        defined, required = nm_symbols("coli_a T 10\ncoli_b U\nweak_u w\nweak_d W 20\n")
        self.assertEqual(defined, {"coli_a", "weak_d"})
        self.assertEqual(required, {"coli_b"})

    def test_exports_do_not_misread_indented_call_as_definition(self):
        source = """
int coli_real(int x) { return x; }
static int coli_local(void) { return 0; }
    coli_not_a_definition(foo)) {
#define coli_alias renamed_copy
int coli_alias(void) { return 0; }
unsigned long long g_v4_a, g_v4_b;
"""
        self.assertEqual(source_exports(source), {"coli_real", "g_v4_a", "g_v4_b"})
        self.assertEqual(strip_literals('unsigned/*comment*/long'), 'unsigned           long')

    def test_source_frontier_preserves_earlier_unmapped_references(self):
        units = {
            "A.o": "int coli_a(void) { return coli_b() + coli_unknown(); }",
            "B.o": "int coli_b(void) { return coli_c(); }",
            "C.o": "int coli_c(void) { return coli_a(); }"}
        graph = source_frontier(units, {"coli_a"}, set())
        self.assertEqual(graph["selected_source_provider_objects"], ["A.o", "B.o", "C.o"])
        self.assertEqual(graph["unmapped_or_header_local_identifiers"], ["coli_unknown"])
        self.assertFalse(graph["is_measured_missing_object_closure"])

    def test_duplicate_source_provider_is_not_silently_chosen(self):
        graph = source_frontier({"A.o": "int coli_a(void) { return 0; }",
                                 "B.o": "int coli_a(void) { return 1; }"}, {"coli_a"}, set())
        self.assertEqual(graph["selected_source_provider_objects"], [])
        self.assertEqual(graph["ambiguous_source_providers"], {"coli_a": ["A.o", "B.o"]})

    def test_existing_object_evidence_matches_negative_and_source_frontier(self):
        result = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        old = json.loads((OUT / "C-continuation-build-failure-audit-v2.json").read_text())
        self.assertEqual(len(result["object_rows"]), 18)
        supplied = set().union(*(set(r["definitions"]) for r in result["object_rows"]))
        required = set().union(*(set(r["undefined"]) for r in result["object_rows"]))
        missing = sorted(s for s in required - supplied if s.startswith(("coli_", "g_v4_")))
        self.assertEqual(missing, old["undefined_symbols"])
        self.assertEqual(missing, result["object_project_symbols_unresolved"])
        source = (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8")
        units = source_units(source)
        units["expert_store_registry.o"] = (ROOT / "c/expert_store_registry.c").read_text(encoding="utf-8")
        graph = source_frontier(units, missing, supplied)
        for key in graph:
            self.assertEqual(graph[key], result["source_frontier"][key])
        overlaps = result["source_frontier"]["potential_duplicate_exports_with_retained_objects"]
        self.assertEqual(overlaps["COLI_V4_UNIT_LAYER_RESIDENT.o"],
                         ["coli_v4_layer_data", "coli_v4_layer_plan", "coli_v4_layer_validate"])
        self.assertEqual(result["new_compilations"], 0)
        self.assertEqual(result["new_links"], 0)
        self.assertEqual(result["native_test_executions"], 0)
        self.assertEqual(result["analyzer_sha256"], sha(ROOT / "c/tools/cascade/analyze_v4_closure.py"))

    def test_frozen_link_plan_is_bounded_conditional_and_not_execution(self):
        plan = json.loads((OUT / "V4-matched-link-plan.json").read_text())
        result_path = OUT / "V4-symbol-closure-analysis.json"
        result = json.loads(result_path.read_text())
        self.assertEqual(plan["analysis_sha256"], sha(result_path))
        self.assertEqual(plan["status"], "FROZEN_CONDITIONAL_NOT_EXECUTED")
        self.assertEqual(plan["provisional_additional_objects"],
                         result["source_frontier"]["selected_source_provider_objects"])
        self.assertIn("HOLD", plan["source_admission"])
        self.assertEqual(plan["limits"]["max_link_commands"], 2)
        self.assertEqual(plan["limits"]["compiler_jobs"], 1)
        self.assertEqual(plan["limits"]["automatic_retries"], 0)
        self.assertEqual(plan["limits"]["native_test_executions"], 0)
        self.assertEqual(plan["limits"]["GPU_jobs"], 0)
        self.assertLessEqual(plan["limits"]["total_wall_s"], 810)
        self.assertEqual([a["id"] for a in plan["matched_link_arms"]],
                         ["A-original", "B-provider-closure"])
        self.assertIn("HOLD", plan["G5"])


if __name__ == "__main__":
    unittest.main()
