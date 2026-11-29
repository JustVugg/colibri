"""Cheap identity/design preflight; no test workload, model or GPU starts."""
import hashlib
import io
import json
import subprocess
import unittest
import zipfile
from run_regression import ROOT, OUT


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


if __name__ == "__main__":
    unittest.main()
