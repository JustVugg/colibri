"""Check Linux x86-64 build selection without running foreign instructions."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == "linux" and platform.machine() == "x86_64"
                     and shutil.which("gcc") and shutil.which("make"),
                     "requires Linux x86-64, GCC and make")
class CheckArchitecture(unittest.TestCase):
    def test_feature_levels(self):
        for arch, flags, expected in (
            ("x86-64", [], "x86-64"),
            ("ivybridge", [], "x86-64-v2"),
            ("haswell", [], "x86-64-v3"),
            ("haswell", ["-mno-fma"], "x86-64-v2"),
            ("haswell", ["-mno-bmi2"], "x86-64-v2"),
        ):
            with self.subTest(arch=arch, flags=flags):
                value = subprocess.check_output(
                    ["gcc", "-march=" + arch, *flags, "-E", "-P", "-x", "c",
                     "tools/check_x86_arch.h"], cwd=ROOT, text=True)
                self.assertEqual(value.strip(), expected)

    def test_release_and_explicit_override(self):
        # Recursive recipes run even with -n. Replace the submake with echo.
        env = os.environ.copy()
        for key in ("MAKEFLAGS", "MAKEOVERRIDES", "MFLAGS", "GNUMAKEFLAGS",
                    "PORTABLE_ARCH", "MAKEFILES"):
            env.pop(key, None)

        def plan(*args):
            return subprocess.check_output(
                ["make", "-n", "MAKE=echo", "CC=gcc", *args],
                cwd=ROOT, env=env, text=True)

        self.assertIn("colibri ARCH=x86-64-v3", plan("portable"))
        self.assertRegex(plan("check"), r"portable PORTABLE_ARCH=x86-64(?:-v[23])?\s")
        self.assertNotIn("portable PORTABLE_ARCH=", plan("check", "PORTABLE_ARCH=x86-64"))
