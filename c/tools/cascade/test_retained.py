"""Retained-source build/qualification receipt gates, not full-suite G5."""
import hashlib
import json
from pathlib import Path
import unittest
from prepare_retained import normalize_header
from run_retained import same_output

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/experiments/cascade"


class RetainedTests(unittest.TestCase):
    def test_retained_source_matches_frozen_prototype_equations(self):
        plan = json.loads((OUT / "retained-plan.json").read_text())
        header = (ROOT / "c/qwen36_sample.h").read_text()
        normalized = normalize_header(header)
        self.assertEqual(hashlib.sha256(normalized.encode()).hexdigest(),
                         plan["source_identity"]["normalized_header_sha256"])
        self.assertTrue(plan["source_identity"]["prototype_equivalent"])
        self.assertIn('getenv("DORY_CPU_SAMPLE_RADIX")', header)
        self.assertIn('enabled=value && !strcmp(value,"1")', header)
        self.assertIn("coli_logit_dump(lo, V)", header)
        self.assertEqual(header.count("sample_prob_sort(rank,"), 2)

    def test_exact_cpu_gates_on_actual_retained_header(self):
        build = json.loads((OUT / "retained-build.json").read_text())
        self.assertTrue(build["complete"])
        self.assertEqual(len(build["runs"]), 6)
        for name in ("test_qwen36_sample", "test_qwen36_sample_radix"):
            runs = [r for r in build["runs"] if r["fixture"] == name]
            self.assertEqual([r["selector"] for r in runs], [None, "1", "other"])
            for run in runs:
                if name.endswith("_radix"):
                    self.assertIn("609 checks, 0 failures", run["output"])
                else:
                    self.assertIn("1612 of 1612", run["output"])
                    self.assertIn("PASSED", run["output"])
        self.assertTrue(all(s["exit_code"] == 0 for s in build["steps"]))
        self.assertIn("retained.exe", build["artifacts"])
        self.assertEqual(build["gpu_jobs"], 0)

    def test_model_hash_mismatch_rejects(self):
        result = {"output_sha256": "abc", "prompt_tokens": 263, "generated_tokens": 32, "limit_reached": 1}
        same_output(result, dict(result))
        with self.assertRaisesRegex(RuntimeError, "output_sha256"):
            same_output(result, dict(result, output_sha256="bad"))

    def test_actual_four_corners_default_and_prefix_paths(self):
        native = json.loads((OUT / "retained-native.json").read_text())
        self.assertTrue(native["complete"])
        cells = native["cells"]
        self.assertEqual({(r["prefix"], r["radix"]) for r in cells},
                         {(0, 0), (0, 1), (1, 0), (1, 1)})
        self.assertIsNone(cells[0]["selector"])
        self.assertIn("(unset)", cells[0]["selector_environment_observation"])
        for cell in cells:
            self.assertTrue(cell["complete"])
            self.assertTrue(cell["owned_process_exited"])
            self.assertEqual(cell["exit_code"], 0)
            self.assertEqual(cell["runtime_fallback_errors"], 0)
            self.assertEqual(cell["sampled_prefix_reuse_reached"], bool(cell["prefix"]))
            self.assertTrue(all(r["diagnostic"] is None for r in cell["requests"]))
            for a, b in zip(cells[0]["requests"], cell["requests"]):
                same_output(a, b)
        for contrast in native["contrasts"]:
            off = next(r for r in cells if r["prefix"] == contrast["prefix"] and r["radix"] == 0)
            on = next(r for r in cells if r["prefix"] == contrast["prefix"] and r["radix"] == 1)
            self.assertEqual(contrast["sampled_request_rate_change_pct"],
                             100*(off["requests"][1]["wall_s"]/on["requests"][1]["wall_s"]-1))
        self.assertEqual(len(json.loads((OUT / "retained-start-ledger.json").read_text())["attempts"]), 4)

    def test_audit_preservation_and_no_G5_promotion_claim(self):
        summary = json.loads((OUT / "retained-summary.json").read_text())
        self.assertTrue(summary["shared_source_retained"])
        self.assertFalse(summary["promoted"])
        self.assertFalse(summary["installed_changes"])
        self.assertIn("pending", summary["G5"])
        audit = json.loads((OUT / "retained-runtime-audit.json").read_text())
        self.assertTrue(audit["passed"])
        self.assertEqual(len(audit["runs"]), 4)
        self.assertTrue(all(all(r["checks"].values()) for r in audit["runs"]))
        self.assertTrue(json.loads((OUT / "retained-preservation.json").read_text())["passed"])


if __name__ == "__main__":
    unittest.main()
