"""Cheap identity/design preflight; no test workload, model or GPU starts."""
import hashlib
import io
import json
import subprocess
import unittest
import zipfile
from run_regression import ROOT, OUT
from summarize_discrimination import signatures


class DiscriminationTests(unittest.TestCase):
    def test_archive_bytes_match_frozen_original_and_canonical_blobs(self):
        plan = json.loads((OUT / "discrimination-plan.json").read_text())
        triage = json.loads((OUT / "regression-triage.json").read_text())
        entries = triage["source_checks"] + triage["template_checks"]
        paths = [e["path"] for e in entries]
        for corrected in (False, True):
            command = ["git", "-c", "core.autocrlf=" + ("false" if corrected else "true"),
                       "archive", "--format=zip", plan["baseline"], *paths]
            raw = subprocess.check_output(command, cwd=ROOT)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                for entry in entries:
                    path = entry["path"]
                    expected = entry.get("private_snapshot_sha256", entry.get("observed_sha256"))
                    if corrected:
                        blob = subprocess.check_output(["git", "show", plan["baseline"] + ":" + path], cwd=ROOT)
                        expected = hashlib.sha256(blob).hexdigest()
                    self.assertEqual(hashlib.sha256(archive.read(path)).hexdigest(), expected, path)

    def test_plan_only_selects_recorded_negative_scope(self):
        plan = json.loads((OUT / "discrimination-plan.json").read_text())
        triage = json.loads((OUT / "regression-triage.json").read_text())
        self.assertEqual(len(plan["cells"]), 3)
        self.assertEqual(plan["budget"]["GPU_model_starts"], 0)
        self.assertFalse(plan["budget"]["automatic_retry"])
        self.assertIn("HOLD", plan["required_fixture_frontier"]["G5"])
        modules = {entry["path"].split("/")[-1][:-3] for entry in triage["source_checks"]}
        self.assertEqual({name.split(".")[1] for name in plan["selectors"]}, modules)

    def test_signatures_ignore_module_prefix_not_failure_status(self):
        a = [{"id": "tests.test_case.Case.test_a", "status": "failure"}]
        b = [{"id": "test_case.Case.test_a", "status": "failure"}]
        self.assertEqual(signatures(a), signatures(b))
        self.assertNotEqual(signatures(a), signatures([dict(b[0], status="pass")]))

    @unittest.skipUnless((OUT / "discrimination-summary.json").exists(), "Discrimination not yet published")
    def test_completed_receipt_does_not_waive_prior_negatives(self):
        result = json.loads((OUT / "discrimination-summary.json").read_text())
        self.assertEqual(result["G5"], "HOLD")
        self.assertFalse(result["promoted"])
        self.assertFalse(result["installed_changes"])
        raw = json.loads((OUT / "discrimination-results.json").read_text())
        self.assertTrue(raw["complete"])
        self.assertEqual(len(raw["cells"]), 3)
        self.assertEqual(result["cost"]["GPU_model_starts"], 0)
        for cell in raw["cells"]:
            self.assertTrue(cell["owned_job_closed"])
            self.assertFalse(cell["timed_out"])
            self.assertTrue(all(c["passed"] for c in cell["identity_checks"]))
        self.assertEqual(result["corrected_pair_identical_test_status_signatures"],
                         signatures(raw["cells"][1]["outcomes"]) == signatures(raw["cells"][2]["outcomes"]))
        prior = json.loads((OUT / "regression-summary.json").read_text())
        reproduced = set(signatures(prior["outcomes"], True)) <= set(signatures(raw["cells"][0]["outcomes"], True))
        self.assertEqual(result["original_baseline_reproduced_all_prior_negative_ids"], reproduced)
        self.assertEqual(raw["prior_receipt_sha256"], prior["raw_receipt_sha256"])
        for cell in raw["cells"][1:]:
            outcomes = signatures(cell["outcomes"])
            for module, cls in (("test_mimo_chat_template", "MimoTemplateTest"),
                                ("test_qwen3_coder_chat_template", "Qwen3CoderTemplateTest")):
                self.assertIn((f"{module}.{cls}.test_template_fixture_is_the_release", "pass"), outcomes)
            self.assertFalse(any("setUpClass" in name for name, _ in outcomes))
            self.assertEqual(cell["counts"]["skip"], 0)


if __name__ == "__main__":
    unittest.main()
