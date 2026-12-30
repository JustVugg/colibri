import os
import shutil
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path


C_DIR = Path(__file__).resolve().parents[1]
# GNU make: the BSDs' own make cannot read this Makefile, and they install GNU make as gmake.
MAKE = shutil.which("gmake" if sys.platform.startswith(("freebsd", "openbsd", "netbsd", "dragonfly")) else "make")


@unittest.skipUnless(MAKE, "make is required")
class MakefilePlatformTests(unittest.TestCase):
    def _dry_run(self, target, triplet, **variables):
        args = [
            MAKE,
            "--no-print-directory",
            "-B",
            "-n",
            target,
            f"TRIPLET={triplet}",
        ]
        args.extend(f"{name}={value}" for name, value in variables.items())
        return subprocess.run(
            args,
            cwd=C_DIR,
            text=True,
            capture_output=True,
            check=True,
        )

    def test_cuda_glibc_compat_opt_out_preserves_other_flags(self):
        default = self._dry_run("backend_cuda.o", "x86_64-unknown-linux-gnu",
                                CUDA=1, CUDA_ARCH="sm_86")
        disabled = self._dry_run("backend_cuda.o", "x86_64-unknown-linux-gnu",
                                 CUDA=1, CUDA_ARCH="sm_86", CUDA_GLIBC_MATH_COMPAT=0)
        before = next(line for line in default.stdout.splitlines()
                      if "-c backend_cuda.cu" in line)
        after = next(line for line in disabled.stdout.splitlines()
                     if "-c backend_cuda.cu" in line)
        # make spells its directory its own way (/d/a/... under MSYS2, where
        # Python has D:/a/...), so the flag is the one naming the header.
        compat = [f for f in before.split()
                  if f.startswith("-Xcompiler=-include,")
                  and f.endswith(f"/{C_DIR.name}/glibc_c23_math_compat.h")]
        self.assertEqual(len(compat), 1, before)
        flag = compat[0]
        self.assertNotIn("glibc_c23_math_compat.h", after)
        self.assertEqual(before.replace(flag, "").split(), after.split())
        stamp = (C_DIR / ".build-config").read_text()
        self.assertIn("CUDA_GLIBC_MATH_COMPAT=0", stamp)

    def test_windows_nt_without_uname_selects_mingw_build(self):
        env = os.environ.copy()
        env["OS"] = "Windows_NT"
        env["PATH"] = ""

        result = subprocess.run(
            [MAKE, "--no-print-directory", "-B", "-n", "colibri"],
            cwd=C_DIR,
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )

        self.assertIn("-o colibri.exe", result.stdout)
        self.assertIn("-fopenmp", result.stdout)
        self.assertIn("-static", result.stdout)

    def test_portable_build_uses_target_architecture(self):
        cases = (
            ("x86_64-unknown-linux-gnu", "-march=x86-64-v3"),
            ("aarch64-unknown-linux-gnu", "-march=armv8-a"),
            ("powerpc64le-unknown-linux-gnu", "-mcpu=power8"),
            ("ppc64le-unknown-linux-gnu", "-mcpu=power8"),
        )

        for triplet, expected_flag in cases:
            with self.subTest(triplet=triplet):
                result = self._dry_run("portable", triplet)
                self.assertIn(expected_flag, result.stdout)

    def test_vk_links_no_vulkan_loader(self):
        # The loader is opened at run time (vk_load.h): a VK=1 binary has to
        # start where there is none, as the release archives' do. Linux takes
        # -ldl for dlopen; Windows stays fully -static (LoadLibrary is kernel32).
        cases = (
            ("x86_64-unknown-linux-gnu", "-o colibri ", ["-pthread", "-ldl"]),
            ("x86_64-w64-mingw32", "-o colibri.exe ", ["-static", "-lpsapi"]),
            # clang's windows-gnu link does not pull winpthread in by itself, so
            # the ARM64 branch links it explicitly (pthread_create & friends).
            ("aarch64-w64-windows-gnu", "-o colibri.exe ", ["-static", "-lpsapi", "-lwinpthread"]),
        )

        for triplet, output, tail in cases:
            with self.subTest(triplet=triplet):
                result = self._dry_run("colibri", triplet, VK=1)
                link = next(
                    line for line in result.stdout.splitlines() if output in line
                )
                self.assertEqual(link.split()[-len(tail):], tail)
                self.assertNotIn("-lvulkan", link)
                self.assertNotIn("-Bdynamic", link)

    def test_clang_mingw_triple_builds_for_windows(self):
        # clang names the MinGW target x86_64-w64-windows-gnu, gcc x86_64-w64-mingw32 (#2286)
        result = self._dry_run("colibri", "x86_64-w64-windows-gnu")
        link = next(
            line for line in result.stdout.splitlines() if "-o colibri.exe " in line
        )
        self.assertEqual(link.split()[-2:], ["-static", "-lpsapi"])

    def test_windows_arm64_triple_builds_for_windows(self):
        # MSYS2's CLANGARM64 shell (Windows on ARM): clang names the target
        # aarch64-w64-windows-gnu. The branch takes clang + LLVM's libomp, the
        # portable armv8-a baseline (NEON is on every aarch64 Windows CPU), and
        # the same -static -lpsapi link as the x86-64 branch (#2286's clang rules).
        result = self._dry_run("colibri", "aarch64-w64-windows-gnu")
        link = next(
            line for line in result.stdout.splitlines() if "-o colibri.exe " in line
        )
        self.assertEqual(link.split()[0], "clang")
        self.assertIn("-march=armv8-a", link)   # ARCH defaults to the armv8-a baseline
        self.assertEqual(link.split()[-5:], ["-lm", "-fopenmp", "-static", "-lpsapi", "-lwinpthread"])

    def test_windows_arm64_arch_flag_split(self):
        # The Linux aarch64 branch's split: armv* ISA strings take -march, core
        # names and native take -mcpu. ARCH=armv8.2-a+dotprod unlocks the int8
        # kernels; ARCH=native the ones this core has.
        cases = (
            ("armv8.2-a+dotprod", "-march=armv8.2-a+dotprod"),
            ("native", "-mcpu=native"),
            ("neoverse-n1", "-mcpu=neoverse-n1"),
        )
        for arch, expected in cases:
            with self.subTest(arch=arch):
                result = self._dry_run("colibri", "aarch64-w64-windows-gnu", ARCH=arch)
                link = next(
                    line for line in result.stdout.splitlines() if "-o colibri.exe " in line
                )
                self.assertIn(expected, link)

    def test_deepseek_v4_windows_link_per_compiler(self):
        # clang links libomp.a: no -pthread (its driver adds winpthreads), no LTO by
        # default (GNU ld lacks LLVM's plugin); gcc's line stays as it was (#2286)
        cases = (
            ("gcc", ["-static", "-pthread", "-flto"]),
            ("clang", ["-lm", "-fopenmp", "-static"]),
        )
        for cc, tail in cases:
            with self.subTest(cc=cc):
                result = subprocess.run(
                    [MAKE, "--no-print-directory", "-B", "-n", "-f",
                     "Makefile.deepseek-v4", "deepseek-v4", "OS=Windows_NT",
                     f"CC={cc}"],
                    cwd=C_DIR, text=True, capture_output=True, check=True,
                )
                link = next(
                    line for line in result.stdout.splitlines()
                    if " -o deepseek_v4.exe " in line
                )
                self.assertEqual(link.split()[0], cc)
                self.assertEqual(link.split()[-3:], tail)

    def test_deepseek_v4_clang_stub_only_when_num_devices_is_unresolved(self):
        # libomp.a's weak omp_get_num_devices stays unresolved with MSYS2's 22.1.7 or
        # binutils 2.46; where it links, no second definition is added (#2286)
        undefined = "libomp.a(kmp_alloc.cpp.obj): undefined reference to `omp_get_num_devices'"
        with tempfile.TemporaryDirectory() as tmp:
            for libomp, error in (("22", undefined), ("23", "")):
                with self.subTest(libomp=libomp):
                    fake = Path(tmp) / f"clang-{libomp}"
                    fake.write_text(
                        "#!/bin/sh\n"
                        '[ "$1" = -dumpmachine ] && { echo x86_64-w64-windows-gnu; exit 0; }\n'
                        f"cat <<'EOF'\n{error}\nEOF\n"
                    )
                    fake.chmod(0o755)
                    result = subprocess.run(
                        [MAKE, "--no-print-directory", "-B", "-n", "-f",
                         "Makefile.deepseek-v4", "backend_loader_dsv4.o",
                         "OS=Windows_NT", f"CC={fake.as_posix()}"],
                        cwd=C_DIR, text=True, capture_output=True, check=True,
                    )
                    compile_line = next(
                        line for line in result.stdout.splitlines()
                        if "-c backend_loader_dsv4.c" in line
                    )
                    self.assertEqual("-DCOLI_OMP_NUM_DEVICES_STUB" in compile_line,
                                     libomp == "22", compile_line)

    def test_freebsd_x86_64_builds_with_clang(self):
        # FreeBSD's own compiler is clang, with libomp in the base system; gcc is a
        # package there. gcc names the target ...-portbld-freebsd, clang ...-unknown-freebsd.
        cases = (
            ("x86_64-unknown-freebsd15.1", {}, "clang"),
            ("x86_64-portbld-freebsd15.1", {}, "clang"),
            ("x86_64-unknown-freebsd15.1", {"CC": "gcc"}, "gcc"),
            ("x86_64-unknown-linux-gnu", {}, "gcc"),
        )

        for triplet, variables, compiler in cases:
            with self.subTest(triplet=triplet, variables=variables):
                result = self._dry_run("colibri", triplet, **variables)
                link = next(
                    line for line in result.stdout.splitlines() if "-o colibri " in line
                )
                self.assertEqual(link.split()[0], compiler)
                self.assertIn("-fopenmp", link)

    def test_darwin_portable_build_does_not_force_x86_architecture(self):
        missing_libomp = "/colibri-test/missing-libomp"
        result = self._dry_run(
            "portable", "arm64-apple-darwin", OMPDIR=missing_libomp
        )

        self.assertIn("clang -O3", result.stdout)
        self.assertNotIn("-mcpu=x86-64-v3", result.stdout)
        self.assertNotIn(missing_libomp, result.stdout)
        self.assertNotIn("-fopenmp", result.stdout)

    def test_dsv4_dll_takes_the_pre_ampere_preset_and_no_tc(self):
        # The loader tells Pascal/Volta/Turing users to build with
        # CUDA_ARCH=portable-pre-ampere NO_TC=1; cuda-dsv4-dll is the Windows build.
        out = self._dry_run("cuda-dsv4-dll", "x86_64-w64-mingw32",
                            CUDA_ARCH="portable-pre-ampere", NO_TC=1).stdout
        self.assertIn("-o coli_cuda_dsv4.dll", out)
        self.assertNotIn("-arch=portable-pre-ampere", out)
        for sm in ("61", "70", "75", "80", "86", "89", "90"):
            self.assertIn(f"arch=compute_{sm},code=sm_{sm}", out)
        self.assertIn("arch=compute_90,code=compute_90", out)
        self.assertIn("-DCOLI_DSV4_NO_TC", out)
        self.assertNotIn("-lcublasLt", out)

    def test_dsv4_dll_refuses_no_tc_with_dsv4_tc(self):
        # NO_TC=1 used to lose silently to DSV4_TC=1 and still link cuBLASLt.
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            self._dry_run("cuda-dsv4-dll", "x86_64-w64-mingw32", NO_TC=1, DSV4_TC=1)
        self.assertIn("NO_TC=1 means DSV4_TC=0", caught.exception.stderr)


if __name__ == "__main__":
    unittest.main()
