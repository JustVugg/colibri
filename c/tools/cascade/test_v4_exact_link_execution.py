"""Saved matched-link evidence tests; no native command replay."""
import json
import unittest
from pathlib import Path
import struct
import tempfile

from analyze_v4_closure import sha
from run_regression import OUT
from run_v4_exact_link import coff_strong, undefined_projects, pe_amd64


class ExactLinkExecutionTests(unittest.TestCase):
    def test_diagnostic_parser_counts_distinct_project_names_only(self):
        text = "undefined reference to `coli_a'\nundefined reference to `coli_a'\nundefined reference to `malloc'\nundefined reference to 'g_v4_b'"
        self.assertEqual(undefined_projects(text), ["coli_a", "g_v4_b"])
        self.assertEqual(undefined_projects("unrelated coli_a"), [])

    def test_sealed_coff_reader_distinguishes_comdat_without_nm(self):
        data = struct.pack("<HHIIIHH", 0x8664, 2, 0, 100, 2, 0, 0)
        data += b"\0" * 36 + struct.pack("<I", 0x20)
        data += b"\0" * 36 + struct.pack("<I", 0x1020)
        data += struct.pack("<8sIhHBB", b"main", 0, 1, 0, 2, 0)
        data += struct.pack("<8sIhHBB", b"refptr", 0, 2, 0, 2, 0)
        data += struct.pack("<I", 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.o"
            path.write_bytes(data)
            strong, weak = coff_strong(path)
            self.assertEqual(strong, {"main"})
            self.assertEqual(weak, {"refptr"})

    def test_saved_execution_obeys_plan_and_retains_exact_commands(self):
        r = json.loads((OUT / "V4-exact-object-link-results.json").read_text())
        p = json.loads((OUT / "V4-exact-object-link-plan.json").read_text())
        self.assertEqual(r["plan_sha256"], sha(OUT / "V4-exact-object-link-plan.json"))
        expected = [p["compile_command"], p["test_nm_command"]] + [a["command"] for a in p["arms"]]
        self.assertEqual([s["command"] for s in r["steps"]], expected[:len(r["steps"])])
        self.assertLessEqual(r["test_compilations"], 1)
        self.assertLessEqual(r["nm_commands"], 1)
        self.assertLessEqual(r["link_commands"], 2)
        self.assertLessEqual(r["wall_s"], p["limits"]["total_wall_s"])
        for key in ("provider_rebuilds", "preprocess_commands", "native_runs", "GPU_jobs",
                    "full_regression_retries", "automatic_retries"):
            self.assertEqual(r[key], 0)
        self.assertFalse(r["integrated"])
        self.assertFalse(r["old_negative_waived"])
        self.assertIn("HOLD", r["G5"])

    def test_matched_link_success_has_expected_control_failure_and_no_runtime_credit(self):
        r = json.loads((OUT / "V4-exact-object-link-results.json").read_text())
        p = json.loads((OUT / "V4-exact-object-link-plan.json").read_text())
        s = json.loads((OUT / "V4-exact-object-link-summary.json").read_text())
        self.assertTrue(r["complete"], r.get("error"))
        self.assertEqual(s["result_sha256"], sha(OUT / "V4-exact-object-link-results.json"))
        self.assertEqual([x["exit_code"] for x in r["steps"]], [0, 0, 1, 0])
        self.assertTrue(all(not x["timed_out"] and x["owned_job_closed"] for x in r["steps"]))
        self.assertEqual(undefined_projects(r["steps"][2]["output"]), p["arms"][0]["expected_project_undefined"])
        self.assertTrue(r["B_valid_x86_64_PE"])
        self.assertEqual(r["prelink_B_missing"], [])
        self.assertTrue(s["same_test_object_both_arms"])
        self.assertTrue(s["all24_original_provider_objects_unchanged"])
        self.assertTrue(s["all616_original_inputs_unchanged"])
        self.assertTrue(s["old_negatives_unchanged"])
        self.assertEqual(s["native_regression_inventory_execution_credit"], 0)
        self.assertFalse(s["integrated"])


if __name__ == "__main__":
    unittest.main()
