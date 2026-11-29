"""Cheap regression gates for evidence exchange; no model or GPU dependency."""
import hashlib
import json
from pathlib import Path
import unittest

OUT = Path(__file__).resolve().parents[3] / "docs/experiments/cascade"


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.extended = json.loads((OUT.parent / "dory-native/TRANSFER_REGISTRY.json").read_text())
        self.registry = self.extended["cascade"]
        self.results = json.loads((OUT / "sample-screen.json").read_text())

    def test_unique_versioned_complete_records(self):
        r = self.registry
        self.assertIsInstance(r["evidence_cost"], dict)
        identities = [(c["id"], c["version"]) for c in r["cues"]]
        self.assertEqual(len(identities), len(set(identities)))
        for c in r["cues"]:
            self.assertTrue(set(r["required_cue_fields"]) <= c.keys())
            self.assertTrue(set(r["required_cascade_fields"]) <= c["cascade"].keys())

    def test_original_preserved(self):
        original = {k: v for k, v in self.extended.items() if k != "cascade"}
        canonical = json.dumps(original, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(canonical).hexdigest(), self.registry["source_canonical_sha256"])
        for c in self.registry["cues"]:
            self.assertEqual(c["provenance"]["registry_sha256"], self.registry["source_snapshot_sha256"])
            self.assertIn(c["original_mechanism_id"], [m["id"] for m in original["mechanisms"]])

    def test_no_false_model_promotion(self):
        self.assertFalse(self.results["promoted"])
        if "native_transfer_trials" in self.registry:
            expected = 19 if "retained_implementation" in self.registry else 15 if "held_out_trials" in self.registry else 10
            self.assertEqual(self.registry["coverage"]["full_model_runs"], expected)
        else:
            self.assertEqual(self.registry["coverage"]["full_model_runs"], 0)
        self.assertIsNone(self.registry["coverage"]["overall_model_gain"])
        self.assertEqual(len(self.results["cases"]), 18)
        for case in self.results["cases"]:
            self.assertTrue(case["exact_tokens_and_rng"])
            self.assertEqual(len(case["runs"]), 15)
            identities = [(x["tokens"], x["next_rng"]) for x in case["runs"]]
            self.assertTrue(all(i == identities[0] for i in identities))
        self.assertEqual(len(self.results["oracle"]), 3)
        for oracle in self.results["oracle"]:
            self.assertIn("1612 of 1612", oracle["output"])
            self.assertIn("PASSED", oracle["output"])

    def test_graph_acyclic(self):
        graph = {}
        for a, b in self.registry["dependency_edges"]:
            graph.setdefault(a, []).append(b)
        def visit(node, stack):
            self.assertNotIn(node, stack)
            for child in graph.get(node, []):
                visit(child, stack | {node})
        for node in graph:
            visit(node, set())

    def test_negative_feedback_retained(self):
        c = next(c for c in self.results["cases"] if
                 c["vocab"] == 248320 and c["shape"] == "peaked" and c["temperature"] == .7 and c["top_p"] == .9)
        self.assertLess(c["median_pair_rate_change_pct"], 0)
        self.assertTrue(any(x["kind"] == "negative_transfer" for x in self.registry["feedback"]))

    def test_edge_identity_and_results(self):
        edges = json.loads((OUT / "sample-edges.json").read_text())
        self.assertEqual(edges["generated_header_sha256"], self.results["sha256"]["generated_header"])
        self.assertTrue(edges["passed"])
        self.assertEqual([r["selector"] for r in edges["runs"]], [None, "1", "other"])
        for run in edges["runs"]:
            self.assertIn("609 checks, 0 failures", run["output"])

    def test_contrasts_recompute_from_raw_pairs(self):
        import statistics
        from summarize import paired
        contrasts = json.loads((OUT / "contrasts.json").read_text())
        self.assertTrue(contrasts["same_build_primary"])
        self.assertEqual(len(contrasts["cases"]), len(self.results["cases"]))
        for raw, derived in zip(self.results["cases"], contrasts["cases"]):
            self.assertEqual(derived["same_build_pairs_pct"], paired(raw, "off"))
            self.assertEqual(derived["same_build_median_pct"], statistics.median(paired(raw, "off")))

    def test_recipient_inventory_and_admission_are_not_results(self):
        import sys
        sys.path.insert(0, str(OUT.parents[2] / "c"))
        from family_registry import family_for_config
        inventory = json.loads((OUT / "recipient-inventory.json").read_text())
        self.assertEqual(family_for_config({"model_type": inventory["model_type"]}).id, "qwen36")
        self.assertEqual(sum(inventory["tensor_types"].values()), inventory["tensor_count"])
        self.assertEqual(inventory["largest_tensor_end"], inventory["weight_bytes"])
        self.assertTrue(inventory["all_tensor_ranges_present"])
        self.assertEqual(len(inventory["weight_sha256"]), 64)
        self.assertFalse(inventory["execution_ready"])
        plan = json.loads((OUT / "serving-admission.json").read_text())
        self.assertEqual(plan["target"]["weights_sha256"], inventory["weight_sha256"])
        if plan["approval_receipt"] is None:
            self.assertEqual(plan["status"], "REQUESTED_NOT_ADMITTED")
        else:
            receipt = json.loads((OUT / "autonomous-approval.json").read_text())
            self.assertEqual(plan["approval_receipt"], receipt["id"])
            self.assertEqual(plan["status"], "USER_AUTHORIZED_BOUNDED_LOCAL_TRIAL")
        self.assertIsNone(plan["measured_model_results"])
        self.assertEqual(plan["gpu_jobs_launched"], 0)
        self.assertEqual(plan["phase_B"]["per_block_pairs"], [["off", "on"], ["on", "off"]])
        prompts = json.loads((OUT / "serving-prompts.json").read_text())
        for block in plan["workload_blocks"]:
            data = prompts[block["prompt_key"]].encode()
            self.assertEqual(len(data), block["prompt_bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), block["prompt_utf8_sha256"])
            if plan.get("preflight_native_token_counts_frozen"):
                self.assertGreater(block["actual_native_tokens"], 0)
                self.assertLessEqual(block["actual_native_tokens"] + 32, 2048)
            else:
                self.assertIsNone(block["actual_native_tokens"])
        catalog = json.loads((OUT / "local-model-candidates.json").read_text())
        self.assertGreaterEqual(len(catalog["candidates"]), 6)
        for model in catalog["candidates"]:
            self.assertEqual(model["engine_family"], "qwen36")
            self.assertTrue(model["tensor_bounds_present"])

    def test_native_transfer_links_match_recorded_results(self):
        summary = json.loads((OUT / "serving-summary.json").read_text())
        trial = self.registry["native_transfer_trials"][0]
        self.assertEqual(trial["observed"], summary["blocks"])
        self.assertFalse(trial["production_accepted"])
        self.assertFalse(summary["promoted"])
        self.assertIsNone(summary["aggregate_model_gain"])
        audit = json.loads((OUT / "serving-runtime-audit.json").read_text())
        self.assertTrue(audit["passed"])
        self.assertEqual(len(audit["runs"]), 10)
        for run in audit["runs"]:
            self.assertTrue(run["log_hash_matches"])
            self.assertTrue(run["full_chain_activated"])
            self.assertEqual(run["fallback_error_matches"], 0)
        held = json.loads((OUT / "heldout-summary.json").read_text())
        trial = self.registry["held_out_trials"][0]
        self.assertEqual(trial["observed"], held["blocks"])
        self.assertFalse(trial["screen_complete"])
        self.assertFalse(trial["production_accepted"])
        self.assertIn("Partial", self.registry["procedure"]["gate_status"]["G3"])
        self.assertEqual(self.registry["coverage"]["held_out_successful_processes"], 5)
        if "retained_implementation" in self.registry:
            retained = self.registry["retained_implementation"]
            self.assertFalse(retained["reviewed_integration"])
            self.assertFalse(retained["default_promoted"])
            self.assertFalse(retained["installed"])
            expected = ("PRIVATE_MATCHED_LINK_PASS_RUNTIME_UNQUALIFIED"
                        if "V4_exact_object_matched_link_results" in self.registry
                        else "EXACT_OBJECT_MATCHED_LINK_PLAN_FROZEN_NOT_EXECUTED"
                        if "V4_exact_object_matched_link_freeze" in self.registry
                        else "PROJECT_SYMBOL_UNION_CLOSED_ACTUAL_LINK_UNQUALIFIED"
                        if "V4_indexer_unused_stage_closure" in self.registry
                        else "INDEXER_EXPORT_ORACLE_HOLD_COMPRESSOR_NOT_ADMITTED"
                        if "V4_indexer_stopped_trial" in self.registry
                        else "INDEXER_UNCHANGED_UNIT_CONDITIONAL_COMPRESSOR_PLAN_FROZEN"
                        if "V4_indexer_scope_freeze" in self.registry
                        else "HYBRID_PRIVATE_QUALIFIED_OPAQUE_INDEXER_ONLY_UNION"
                        if "V4_private_hybrid_state_qualification" in self.registry
                        else "HYBRID_STATE_QUALIFICATION_FROZEN_SEVEN_OBSERVED_NAMES"
                        if "V4_hybrid_state_qualification_freeze" in self.registry
                        else "ENGINE_CONFIG_PRIVATE_QUALIFIED_SEVEN_SYMBOLS_OPEN"
                        if "V4_private_engine_config_qualification" in self.registry
                        else "ENGINE_CONFIG_QUALIFICATION_FROZEN_EIGHT_OBSERVED_NAMES"
                        if "V4_engine_config_qualification_freeze" in self.registry
                        else "HEAD_CACHE_OBJECT_CLOSED_EIGHT_SYMBOLS_OPEN"
                        if "V4_head_cache_object_closure" in self.registry
                        else "HELPER_INTEGRATION_HELD_HEAD_CACHE_OBJECT_PLAN_FROZEN"
                        if "V4_remaining_review_partition" in self.registry
                        else "PRIVATE_HELPER_QUALIFIED_NINE_DEPENDENCIES_OPEN"
                        if "V4_private_helper_qualification" in self.registry
                        else "HELPER_SOURCE_ROUTE_RESOLVED_QUALIFICATION_FROZEN"
                        if "V4_helper_qualification_freeze" in self.registry
                        else "RESIDENT_ADDITION_REJECTED_HELPER_SOURCE_AUTHORITY_OPEN"
                        if "V4_resident_preprocessing" in self.registry
                        else "V4_LINK_PLAN_FROZEN_SOURCE_ADMISSION_HOLD"
                        if "V4_symbol_closure" in self.registry
                        else "NATIVE_C_RECEIPT_EVALUATED_PYTHON_AND_RECIPIENT_AUDIT_OPEN"
                        if "native_C_continuation" in self.registry
                        else "TARGETED_PREFIX_VALIDATED_C_CONTINUATION_OPEN_AUDIT_HELD"
                        if "targeted_fixture_and_configuration" in self.registry
                        else "CONFIGURED_FULL_CPU_RECEIPT_EVALUATED_ACTUAL_RECIPIENT_AUDIT_OPEN"
                        if "configured_full_CPU_regression" in self.registry
                        else "FIXTURE_REPAIRS_VALIDATED_GENERATED_QWEN_G5_SCOPE_OPEN"
                        if "fixture_repairs" in self.registry
                        else "BASELINE_DISCRIMINATED_REQUIRED_FIXTURE_GAPS_OPEN"
                        if "regression_discrimination" in self.registry
                        else "CPU_BLOCK_EXECUTED_REQUIRED_G5_GAPS_OPEN"
                        if "configured_CPU_regression" in self.registry
                        else "CONFIGURED_REGRESSION_SCOPE_NEXT_NOT_EXECUTED")
            self.assertEqual(self.registry["next_experiment"]["status"], expected)
        else:
            self.assertEqual(self.registry["next_experiment"]["status"], "NEXT_SOURCE_QUALIFICATION_NOT_EXECUTED")


if __name__ == "__main__":
    unittest.main()
