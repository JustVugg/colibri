"""What the launcher puts in an engine's environment must pass that engine's
coli_env_check(): with COLI_ENV_STRICT=1 a variable that is ours but not
registered for the engine exits with status 2 before the model loads (#3246)."""
import argparse
import importlib.machinery
import importlib.util
import os
import re
import unittest
from pathlib import Path
from unittest import mock

from tools import check_env_registry as registry


HERE = Path(__file__).resolve().parent.parent
ENV_H = HERE / "coli_env.h"


def load_cli():
    loader = importlib.machinery.SourceFileLoader("coli_env_registry_test", str(HERE / "coli"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def read_registry():
    """coli_env.h as coli_env_check() reads it: the rows' engine bits and flags,
    the prefixes that make a variable ours, and the launcher's own names."""
    source = ENV_H.read_text()
    rows = {}
    for m in re.finditer(r'^\s*\{"([A-Z0-9_]+)"\s*,\s*CE_[A-Z]+\s*,\s*([^,]+),\s*([^,]+),',
                         source, re.M):
        rows[m.group(1)] = (set(re.findall(r"CE_[A-Z0-9]+", m.group(2))),
                            set(re.findall(r"CE_[A-Z0-9]+", m.group(3))))
    ours = re.search(r"coli_env_is_ours\(const char \*n\) \{.*?prefixes\[\] = \{(.*?)\};",
                     source, re.S).group(1)
    launcher = re.search(r"coli_env_launcher_only\(const char \*n\) \{(.*?)\}", source, re.S).group(1)
    return rows, tuple(re.findall(r'"([A-Z0-9_]+)"', ours)), set(re.findall(r'"([A-Z0-9_]+)"', launcher))


def refused(env, bit, registry_):
    """The names coli_env_check(bit, ...) counts as problems in env."""
    rows, prefixes, launcher_only = registry_
    problems = []
    for name in env:
        row = rows.get(name)
        if row is None:
            if name.startswith(prefixes) and name not in launcher_only:
                problems.append(name + " (unknown)")
            continue
        engines, flags = row
        if engines and bit not in engines and "CE_LAUNCHER" not in flags:
            problems.append(name + " (not read by this engine)")
    return sorted(problems)


class LauncherEnvRegistryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()
        cls.registry = read_registry()

    def test_registry_parse_matches_the_table(self):
        rows, prefixes, launcher_only = self.registry
        self.assertEqual(set(rows), set(registry.scan_registry()))
        self.assertIn("V4_", prefixes)
        self.assertIn("COLI_SERVE_PORT", launcher_only)

    def launch_env(self, arch, environ, **flags):
        values = dict(model="/models/m", ngen=8, temp=0.0, ram=0, ctx=0, gpu=None, vram=0,
                      auto_tier=False, no_tune_profile=True, policy="quality", kv_slots=1)
        values.update(flags)
        with mock.patch.dict(os.environ, environ, clear=True), \
             mock.patch.object(self.cli, "dsv4_cuda_available", return_value=True), \
             mock.patch.object(self.cli, "cuda_binary", return_value=True), \
             mock.patch.object(self.cli, "vulkan_binary", return_value=False), \
             mock.patch.object(self.cli, "engine_for", return_value="/engines/x"), \
             mock.patch("resource_plan.performance_core_count", return_value=0):
            env = self.cli.env_for_engine(argparse.Namespace(**values), arch)
        return {k: v for k, v in env.items() if k not in environ}

    def test_deepseek_v4_launch_environment_passes_strict_validation(self):
        for environ, flags in (({}, {}), ({"COLI_CUDA": "1"}, {}),
                               ({"COLI_CUDA": "1"}, {"vram": 4}), ({}, {"gpu": "auto"}), ({}, {"gpu": "none"})):
            with self.subTest(environ=environ, **flags):
                env = self.launch_env("deepseek_v4", environ, **flags)
                self.assertEqual(refused(env, "CE_DSV4", self.registry), [])

    def test_sibling_launch_environments_pass_strict_validation(self):
        for arch, bit in (("deepseek_v41", "CE_DSV41"), ("glm53", "CE_GLM53"),
                          ("qwen36", "CE_QWEN"), ("qwen38", "CE_QWEN38"), ("kimi", "CE_KIMI"),
                          ("olmoe", "CE_OLMOE"), ("inkling", "CE_INKLING"), ("mimo", "CE_MIMO")):
            for environ, flags in (({}, {}), ({"COLI_CUDA": "1"}, {}), ({}, {"gpu": "auto"}), ({}, {"gpu": "none"})):
                with self.subTest(arch=arch, environ=environ, **flags):
                    env = self.launch_env(arch, environ, **flags)
                    self.assertEqual(refused(env, bit, self.registry), [])


if __name__ == "__main__":
    unittest.main()
