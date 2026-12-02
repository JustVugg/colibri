"""Fixture/configuration proof and cache-admission helper tests; no workload rerun."""
import json
import struct
import unittest
from continue_c_regression import valid_pe
from run_regression import OUT, ROOT


class TargetedTests(unittest.TestCase):
    def test_unmodified_prefix_contract_passes_on_correct_fixture(self):
        result = json.loads((OUT / "targeted-discrimination-results.json").read_text())
        self.assertTrue(result["complete"])
        self.assertEqual(result["prefix_tests_run"], 6)
        self.assertTrue(all(r["status"] == "pass" for r in result["prefix_outcomes"]))
        self.assertTrue(all(r["byte_identical_to_base"] for r in result["source_controls"]))
        self.assertTrue(result["OLMOE_rule_identical_to_base"])
        self.assertIn("qwen36_tiny_v320_c/model-globals.safetensors", result["fixture_files"])
        self.assertEqual(result["GPU_jobs"], 0)
        self.assertFalse(result["old_negatives_waived"])

    def test_fresh_probes_do_not_prove_original_failure_resolved(self):
        result = json.loads((OUT / "targeted-discrimination-results.json").read_text())
        self.assertEqual([r["condition"] for r in result["probes"]], ["sanitized", "explicit-native"])
        for probe in result["probes"]:
            self.assertTrue(probe["olmoe_target_found"])
            self.assertTrue(probe["preprocessing_succeeded"])
            self.assertTrue(all(c["exit_code"] == 0 for c in probe["preprocessor_calls"]))
        original = json.loads((OUT / "full-regression-summary.json").read_text())
        self.assertFalse(original["configured_successful"])
        self.assertTrue(any("test_makefile_vk_obj" in r["id"] for r in original["negative_python_events"]))

    def test_fixture_binding_is_strict_and_preserves_global128(self):
        result = json.loads((OUT / "prefix-fixture-binding-results.json").read_text())
        self.assertTrue(result["complete"])
        self.assertEqual(result["tests_run"], 9)
        self.assertTrue(result["original128_preserved"])
        self.assertTrue(all(r["status"] == "pass" for r in result["outcomes"]))
        self.assertTrue(result["owned_job_closed"])
        self.assertIn("HOLD", result["G5"])

    def test_PE_bounds_reject_truncated_and_wrong_ABI_cache(self):
        raw = bytearray(260)
        raw[:2] = b"MZ"
        struct.pack_into("<I", raw, 60, 64)
        raw[64:68] = b"PE\0\0"
        struct.pack_into("<HH", raw, 68, 0x8664, 1)
        struct.pack_into("<H", raw, 84, 112)
        struct.pack_into("<H", raw, 88, 0x20B)
        struct.pack_into("<II", raw, 200 + 16, 4, 256)
        self.assertTrue(valid_pe(raw))
        self.assertFalse(valid_pe(raw[:259]))
        struct.pack_into("<H", raw, 68, 0x14C)
        self.assertFalse(valid_pe(raw))
        self.assertFalse(valid_pe(b"MZ"))

    def test_cache_admission_preserves_initial_hold_and_only_explained_refresh(self):
        old = json.loads((OUT / "C-cache-preflight.json").read_text())
        new = json.loads((OUT / "C-cache-preflight-v2.json").read_text())
        diagnostic = json.loads((OUT / "C-cache-invalidation-diagnostic.json").read_text())
        self.assertFalse(old["complete"])
        self.assertTrue(new["complete"])
        self.assertEqual(new["sealed_cache_verified"], 135)
        self.assertEqual(new["native_source_files_verified"], 666)
        self.assertEqual(new["sealed_entries_planned_for_rebuild"], old["sealed_entries_planned_for_rebuild"])
        self.assertEqual(new["sealed_entries_planned_for_rebuild"],
                         ["tests/test_olmoe_segment_lifecycle.exe"])
        self.assertEqual(new["configured_unique_entries"] + sum(n-1 for n in new["duplicate_aliases"].values()),
                         new["configured_entries"])
        self.assertTrue(diagnostic["dry_run_only"])
        self.assertEqual(diagnostic["native_compilations"], 0)
        self.assertFalse(diagnostic["old_failure_waived"])
        self.assertIn("Historical", new["compiler_seal_scope"])

    def test_native_continuation_failure_never_becomes_execution_credit(self):
        result = json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())
        summary = json.loads((OUT / "C-continuation-summary.json").read_text())
        self.assertFalse(result["complete"])
        self.assertEqual(result["C_tests"], [])
        build = next(r for r in result["steps"] if r["name"] == "remaining-build")
        self.assertEqual(build["exit_code"], 2)
        self.assertFalse(build["timed_out"])
        self.assertTrue(build["owned_job_closed"])
        self.assertEqual(summary["unique_entries_executed"], 0)
        self.assertTrue(all(n == 0 for n in summary["status_counts"].values()))
        self.assertFalse(summary["old_full_suite_receipt_waived"])
        self.assertIn("HOLD", summary["G5"])

    def test_link_source_hypothesis_is_not_a_repaired_or_retried_build(self):
        result = json.loads((OUT / "C-continuation-build-failure-audit.json").read_text())
        self.assertEqual(len(result["undefined_symbols"]), 11)
        self.assertEqual(len(result["source_provider_map"]), 5)
        self.assertTrue(all(not r["provider_in_link_command"] for r in result["source_provider_map"]))
        self.assertTrue(all(r["byte_identical_to_integration_base"] for r in result["source_identity"]))
        self.assertTrue(result["V4_test_link_block_identical_to_integration_base"])
        self.assertIn("LTO=0", result["configuration_scope"])
        self.assertTrue(result["only_approved_cached_binary_changed"])
        self.assertTrue(all(r["backup_matches"] for r in result["preserved_prior_artifacts"]))
        self.assertEqual(result["new_builds_or_retries"], 0)
        self.assertEqual(result["native_test_executions"], 0)
        self.assertFalse(result["availability_is_passed_credit"])

    def test_corrected_provider_units_match_actual_source_guard_lines(self):
        result = json.loads((OUT / "C-continuation-build-failure-audit-v2.json").read_text())
        source = (ROOT / "c/deepseek_v4.c").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(result["source_provider_map"]), 11)
        self.assertEqual({r["symbol"] for r in result["source_provider_map"]},
                         set(result["undefined_symbols"]))
        self.assertEqual(len({r["guarded_unit"] for r in result["source_provider_map"]}), 5)
        for row in result["source_provider_map"]:
            self.assertEqual(source[row["unit_guard_line"] - 1], "#ifdef " + row["guarded_unit"])
            self.assertIn(row["symbol"], source[row["definition_line"] - 1])
            enclosing = [line for line in source[:row["definition_line"]]
                         if line.startswith("#ifdef COLI_V4_UNIT_")][-1]
            self.assertEqual(enclosing, "#ifdef " + row["guarded_unit"])
            self.assertFalse(row["provider_in_link_command"])
            if row["symbol"] in {"coli_v4_hybrid_enabled", "coli_v4_hot_split_on",
                                 "coli_v4_gpu_resident_first"}:
                self.assertEqual(row["guarded_unit"], "COLI_V4_UNIT_BLOCK_HYBRID")
        self.assertEqual(result["supersedes_source_map"], "C-continuation-build-failure-audit.json")
        self.assertEqual(result["new_builds_or_retries"], 0)


if __name__ == "__main__":
    unittest.main()
