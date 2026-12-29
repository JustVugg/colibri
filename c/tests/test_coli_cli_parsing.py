"""c/coli CLI parsing: malformed env vars must not crash unrelated commands (#3342),
and common options before the subcommand must survive (#3343)."""
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

C = Path(__file__).resolve().parent.parent
COLI = C / "coli"

_loader = importlib.machinery.SourceFileLoader("coli_cli_mod", str(COLI))
_spec = importlib.util.spec_from_loader("coli_cli_mod", _loader)
coli = importlib.util.module_from_spec(_spec)
_loader.exec_module(coli)


class ColiCliParsingTest(unittest.TestCase):
    def _run_coli(self, args, env_overrides):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.update(env_overrides)
        return subprocess.run(
            [sys.executable, str(COLI), *args],
            env=env,
            text=True,
            capture_output=True,
            timeout=10,
        )

    def test_malformed_env_vars_do_not_crash_version_or_unrelated_commands(self):
        bad_env = {
            "COLI_KV_SLOTS": "",
            "COLI_MAX_QUEUE": "abc",
            "COLI_QUEUE_TIMEOUT": "nope",
            "CLUSTER_WORKER_PORT": "xyz",
            "COLI_POLICY": "fast",
        }
        res = self._run_coli(["--version"], bad_env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("colibri", res.stdout)

        res_help = self._run_coli(["status", "--help"], bad_env)
        self.assertEqual(res_help.returncode, 0, res_help.stderr)

    def test_malformed_env_var_on_relevant_command_reports_variable_name(self):
        for args, var in (
            (["serve"], "COLI_KV_SLOTS"),
            (["web"], "COLI_MAX_QUEUE"),
            (["plan"], "COLI_POLICY"),
            (["cluster", "worker"], "CLUSTER_WORKER_PORT"),
        ):
            with self.subTest(args=args, var=var):
                res = self._run_coli(args, {var: "bad_val"})
                self.assertEqual(res.returncode, 2)
                self.assertIn(var, res.stderr)
                self.assertNotIn("Traceback", res.stderr)

    def test_common_options_before_subcommand_survive(self):
        ns = coli.parse_cli_args([
            "--model", "/tmp/my-model",
            "--ram", "64",
            "--gpu", "0",
            "--auto-tier",
            "--think",
            "chat",
        ])
        self.assertEqual(ns.cmd, "chat")
        self.assertEqual(ns.model, "/tmp/my-model")
        self.assertEqual(ns.ram, 64)
        self.assertEqual(ns.gpu, "0")
        self.assertTrue(ns.auto_tier)
        self.assertTrue(ns.think)

        # Subcommand option overrides top-level option
        ns2 = coli.parse_cli_args(["--model", "/a", "--no-think", "chat", "--model", "/b", "--think"])
        self.assertEqual(ns2.model, "/b")
        self.assertTrue(ns2.think)

        # Default think stays None when neither --think nor --no-think is passed
        ns3 = coli.parse_cli_args(["chat"])
        self.assertIsNone(ns3.think)


if __name__ == "__main__":
    unittest.main()
