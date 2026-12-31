"""Makefile.deepseek-v4 reads HIP_ARCH as the parent Makefile does (#3667).

The V4 sub-build handed HIP_ARCH to hipcc as one argument, so a list came out as
`--offload-arch=gfx1032 gfx1100` and hipcc took gfx1100 for an input file, and it never
passed -DCOLI_HIP_NO_WMMA, so a card without matrix cores (gfx1032) reached rocWMMA's
headers through backend_gpu_compat.h. The parent emits one --offload-arch per card and
the define when any card in the list is one of its NO_WMMA_ARCHS.

A dry run (make -n) in a copy of the sources: no ROCm, no hipcc, nothing compiled.
`native` is resolved by a stand-in rocm_agent_enumerator.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

C_DIR = Path(__file__).resolve().parent.parent
MAKE = shutil.which("gmake" if sys.platform.startswith(("freebsd", "openbsd", "netbsd", "dragonfly")) else "make")


def no_wmma_archs(text, name):
    """The names in `name = ...` of a Makefile, continuation lines included."""
    m = re.search(rf"^{name}\s*=\s*((?:.*\\\n)*.*)$", text, re.M)
    return m.group(1).replace("\\\n", " ").split()


@unittest.skipUnless(MAKE and sys.platform.startswith("linux"), "the V4 HIP build is Linux-only and needs GNU make")
class DeepseekV4HipArchFlagsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        for pattern in ("Makefile.deepseek-v4*", "deepseek_v4.c", "*.h", "*.inc", "*.cu", "*.cuh"):
            for src in C_DIR.glob(pattern):
                shutil.copy(src, self.dir / src.name)
        rocm = self.dir / "rocm" / "bin"
        rocm.mkdir(parents=True)
        enumerator = rocm / "rocm_agent_enumerator"
        enumerator.write_text("#!/bin/sh\necho gfx000\necho gfx1032\n", encoding="utf-8")
        enumerator.chmod(0o755)
        self.rocm = rocm.parent

    def flags(self, arch, rocm=None):
        """The hipcc command that would compile backend_cuda_dsv4.o, as a list of words."""
        run = subprocess.run([MAKE, "-n", "-B", "-f", "Makefile.deepseek-v4", "HIP=1", f"HIP_ARCH={arch}",
                              f"ROCM_HOME={rocm or self.rocm}", "backend_cuda_dsv4.o"],
                             cwd=self.dir, text=True, capture_output=True, check=False, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        line = next(l for l in run.stdout.splitlines() if "backend_cuda_dsv4.cu" in l and " -o " in l)
        return line.split()

    def offload(self, words):
        return [w for w in words if w.startswith("--offload-arch")]

    def test_a_list_is_one_offload_arch_per_card(self):
        for arch in ("gfx1032 gfx1100", "gfx1032,gfx1100"):
            with self.subTest(arch=arch):
                words = self.flags(arch)
                self.assertEqual(self.offload(words), ["--offload-arch=gfx1032", "--offload-arch=gfx1100"])
                self.assertNotIn("gfx1100", words)   # not a bare word hipcc reads as an input file
                self.assertIn("-DCOLI_HIP_NO_WMMA", words)   # one card without matrix cores: off for the binary

    def test_wmma_only_where_every_card_has_it(self):
        self.assertIn("-DCOLI_HIP_NO_WMMA", self.flags("gfx1032"))
        self.assertNotIn("-DCOLI_HIP_NO_WMMA", self.flags("gfx1100"))
        self.assertNotIn("-DCOLI_HIP_NO_WMMA", self.flags("gfx1100 gfx1201"))

    def test_native_is_this_machine_s_cards(self):
        words = self.flags("native")
        self.assertEqual(self.offload(words), ["--offload-arch=gfx1032"])
        self.assertIn("-DCOLI_HIP_NO_WMMA", words)
        self.assertNotIn("-mwavefrontsize64", words)   # native leaves the 64-lane waves off, as before

    def test_native_with_no_card_stops(self):
        run = subprocess.run([MAKE, "-n", "-B", "-f", "Makefile.deepseek-v4", "HIP=1",
                              f"ROCM_HOME={self.dir / 'none'}", "backend_cuda_dsv4.o"],
                             cwd=self.dir, text=True, capture_output=True, check=False, timeout=120)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("rocm_agent_enumerator found no GPUs", run.stderr)

    def test_the_list_is_the_parent_s(self):
        parent = (C_DIR / "Makefile").read_text(encoding="utf-8")
        v4 = (C_DIR / "Makefile.deepseek-v4").read_text(encoding="utf-8")
        self.assertEqual(no_wmma_archs(v4, "V4_NO_WMMA_ARCHS"), no_wmma_archs(parent, "NO_WMMA_ARCHS"))


if __name__ == "__main__":
    unittest.main()
