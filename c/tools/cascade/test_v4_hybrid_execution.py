"""Private hybrid qualification evidence, never recompiles or reruns profiles."""
import json
import unittest

from analyze_v4_closure import sha, nm_symbols
from freeze_v4_hybrid_state import FUNCTIONS, STORAGE
from preprocess_v4_resident import definition_records
from qualify_v4_hybrid_state import split_source, tagged_nm, external_project_functions
from qualify_v4_engine_config import symbol_table
from run_regression import ROOT, OUT


class HybridExecutionTests(unittest.TestCase):
    def test_shared_move_preserves_all_original_bodies_declarations(self):
        scope = json.loads((OUT / "V4-hybrid-state-scope.json").read_text())
        plan = json.loads((OUT / "V4-hybrid-state-qualification-plan.json").read_text())
        source = (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8")
        modified = split_source(source, scope, plan["implementation"]["shared_guard"])
        expected = {r["symbol"]: r["definition"] for r in scope["function_definitions"]}
        self.assertEqual({r["symbol"]: r["definition"] for r in definition_records(modified, FUNCTIONS)}, expected)
        for row in scope["storage_declarations"]:
            self.assertEqual(modified.count(row["declaration"]), 1)
        self.assertIn("v4_hot_group_run", modified)

    def test_parser_separates_storage_static_prefix_and_tagged_objects(self):
        text = ("static inline __attribute__((unused))\nvoid coli_local(void) {}\n"
                "int coli_external(void) { return 0; }\n"
                "unsigned long long g_v4_a, g_v4_b;\n")
        self.assertEqual(external_project_functions(text), {"coli_external"})
        tagged = "a.o: coli_a T 0\nb.o: reference_coli_a T 0\n"
        self.assertEqual(nm_symbols(tagged_nm(tagged, "a.o")), ({"coli_a"}, set()))
        self.assertEqual(nm_symbols(tagged_nm(tagged, "b.o")), ({"reference_coli_a"}, set()))

    def test_frozen_execution_counts_and_raw_gates(self):
        r = json.loads((OUT / "V4-hybrid-state-qualification-results.json").read_text())
        self.assertTrue(r["complete"], r.get("error"))
        self.assertEqual(r["plan_sha256"], sha(OUT / "V4-hybrid-state-qualification-plan.json"))
        self.assertEqual((r["preprocess_commands"], r["compile_commands"], r["nm_commands"],
                          r["links"], r["native_selector_processes"]), (6, 10, 6, 2, 24))
        self.assertEqual(len(r["steps"]), 48)
        self.assertTrue(all(x["exit_code"] == 0 and not x["timed_out"] and x["owned_job_closed"]
                            for x in r["steps"]))
        self.assertEqual(len(r["stages"]), 7)
        self.assertTrue(all(r["stages"].values()))
        self.assertLessEqual(r["wall_s"], 300)
        self.assertFalse(r["integrated"])
        self.assertFalse(r["old_negatives_waived"])
        self.assertEqual(r["GPU_jobs"], 0)
        self.assertEqual(r["full_links"], 0)
        self.assertEqual(r["full_regression_retries"], 0)

    def test_actual_owner_cells_and_fresh_profile_coverage(self):
        r = json.loads((OUT / "V4-hybrid-state-qualification-results.json").read_text())
        plan = json.loads((OUT / "V4-hybrid-state-qualification-plan.json").read_text())
        self.assertEqual(symbol_table(r["owner_nm"]["original"]), symbol_table(r["owner_nm"]["candidate"]))
        self.assertEqual(nm_symbols(r["owner_nm"]["original"])[1], nm_symbols(r["owner_nm"]["candidate"])[1])
        for cell in r["cells"].values():
            self.assertEqual(set(cell["definitions"]), set(FUNCTIONS + STORAGE) if cell["GPU_TIER"] else set())
        self.assertEqual({(row["cell"], row["profile_id"]) for row in r["profiles"]},
                         {(cell, row["id"]) for cell in ("T1D0", "T1D1") for row in plan["fresh_process_profiles"]})
        self.assertTrue(all(row["result"]["matched"] for row in r["profiles"]))
        self.assertEqual(r["total_checks"], sum(row["result"]["checks"] for row in r["profiles"]))
        self.assertEqual(r["recomputed_original_symbol_union"], ["coli_v4_indexer_compressed_values"])
        self.assertTrue(r["original_objects_unchanged"])
        self.assertTrue(r["all_other_original_inputs_unchanged"])

    def test_summary_and_union_use_only_production_namespace_helpers(self):
        r = json.loads((OUT / "V4-hybrid-state-qualification-results.json").read_text())
        summary = json.loads((OUT / "V4-hybrid-state-summary.json").read_text())
        self.assertEqual(summary["result_sha256"], sha(OUT / "V4-hybrid-state-qualification-results.json"))
        self.assertEqual(summary["private_patch_sha256"], sha(OUT / "V4-hybrid-state-private-candidate.patch"))
        self.assertEqual(nm_symbols(r["owner_nm"]["original"]), nm_symbols(r["owner_nm"]["candidate"]))
        old = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        head = json.loads((OUT / "V4-head-cache-closure-results.json").read_text())
        layer = json.loads((OUT / "V4-helper-summary.json").read_text())
        engine = json.loads((OUT / "V4-engine-config-summary.json").read_text())
        defined = set().union(*(set(row["definitions"]) for row in old["object_rows"]))
        required = set().union(*(set(row["undefined"]) for row in old["object_rows"]))
        for symbols in (head["nm_stdout"], layer["helper_nm"], engine["helper_nm"], r["cells"]["T1D1"]["nm"]):
            d, u = nm_symbols(symbols)
            defined.update(d)
            required.update(u)
        remaining = sorted(s for s in required - defined if s.startswith(("coli_", "g_v4_")))
        self.assertEqual(remaining, summary["remaining_original_symbol_union"])
        self.assertEqual(remaining, ["coli_v4_indexer_compressed_values"])
        self.assertEqual(summary["native_regression_inventory_execution_credit"], 0)
        self.assertFalse(summary["repository_native_source_changed"])
        self.assertFalse(summary["integrated"])


if __name__ == "__main__":
    unittest.main()
