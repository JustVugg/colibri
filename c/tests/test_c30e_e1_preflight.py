import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


TOOL = Path(__file__).resolve().parents[1] / "tools" / "c30e_e1_preflight.py"
spec = importlib.util.spec_from_file_location("e1_preflight", TOOL)
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


class PreflightTests(unittest.TestCase):
    def test_missing_everything_fails_closed(self):
        result = preflight.preflight()
        self.assertFalse(result["ready"])
        self.assertTrue(all(not check["ok"] for check in result["checks"].values()))

    def test_observable_checks_pass_but_unverified_gates_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "candidate"
            binary.write_text("not run")
            binary.chmod(0o700)
            result = preflight.preflight(binary, tmp)
            self.assertTrue(result["checks"]["isolated_binary"]["ok"])
            self.assertTrue(result["checks"]["evidence_directory"]["ok"])
            self.assertFalse(result["ready"])
            for key in ("source_linked_binary", "model_identity",
                        "effective_configuration", "registration_dispatch_accounting",
                        "memory_service_safety", "evidence_capture", "numerical_comparison"):
                self.assertFalse(result["checks"][key]["ok"], key)
            self.assertEqual(sorted(os.listdir(tmp)), ["candidate"])

    def test_invalid_paths_and_non_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "candidate"
            binary.write_text("not executable")
            binary.chmod(0o600)
            self.assertFalse(preflight.check_binary(binary)[0])
            self.assertFalse(preflight.check_binary(Path(tmp) / "missing")[0])
            self.assertFalse(preflight.check_binary(tmp)[0])
            self.assertFalse(preflight.check_evidence_directory(binary)[0])
            self.assertFalse(preflight.check_evidence_directory(Path(tmp) / "missing")[0])

    def test_symlink_to_production_directory_is_not_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            production = Path(tmp) / "production"
            production.mkdir()
            target = production / "binary"
            target.write_text("not run")
            target.chmod(0o700)
            link = Path(tmp) / "candidate"
            link.symlink_to(target)
            with patch.object(preflight, "C_DIR", production.resolve()):
                self.assertFalse(preflight.check_binary(link)[0])

    def test_cli_is_machine_readable_and_rejects_unverifiable_claims(self):
        run = subprocess.run([sys.executable, str(TOOL)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertFalse(json.loads(run.stdout)["ready"])
        run = subprocess.run([sys.executable, str(TOOL), "--dispatch-proven"],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)

    def test_hard_link_to_frozen_binary_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            production = Path(tmp) / "production"
            production.mkdir()
            frozen = production / "qwen36"
            frozen.write_text("frozen")
            frozen.chmod(0o700)
            link = Path(tmp) / "candidate"
            os.link(frozen, link)
            with patch.object(preflight, "C_DIR", production.resolve()):
                self.assertFalse(preflight.check_binary(link)[0])

    def test_manifest_cannot_assert_readiness_without_linked_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({
                "schema": "c30e-e1-preflight-v2",
                "effective_configuration": {"passed": True},
            }))
            result = preflight.preflight(None, tmp, manifest)
            self.assertFalse(result["ready"])
            self.assertFalse(result["checks"]["qualification_manifest"]["ok"])


if __name__ == "__main__":
    unittest.main()
