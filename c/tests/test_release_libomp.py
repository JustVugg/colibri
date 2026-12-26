"""A macOS engine package must start on a Mac without Homebrew (#3566).

The engines are linked to the build machine's libomp.dylib by its absolute path, so
release_components.py puts that library in the package and points the engines at it.
A stand-in library and engine, built here: no libomp and no Homebrew are needed.
"""
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

C_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TOOL = os.path.join(C_DIR, "tools", "release_components.py")


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("clang"), "needs macOS's linker tools")
class MacEnginePackage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.brew = os.path.join(self.tmp, "brew")   # the build machine's prefix, outside the package
        self.bins = os.path.join(self.tmp, "bins")
        self.dist = os.path.join(self.tmp, "dist")
        os.makedirs(self.brew)
        os.makedirs(self.bins)

    def build(self, library):
        lib = os.path.join(self.brew, library)
        self.clang("int answer(void) { return 42; }", "-dynamiclib", "-install_name", lib, "-o", lib)
        self.clang("int answer(void); int main(void) { return answer() != 42; }",
                   lib, "-o", os.path.join(self.bins, "qwen36"))

    def clang(self, source, *args):
        path = os.path.join(self.tmp, "source.c")
        with open(path, "w", encoding="utf-8") as f:
            f.write(source)
        subprocess.run(["clang", path, *args], check=True, capture_output=True)

    def package(self):
        return subprocess.run([sys.executable, TOOL, "engine", "--platform", "macos-arm64", "--flavor", "metal",
                               "--backends", "cpu", "--version", "9.9.9", "--bin-dir", self.bins,
                               "--out", self.dist], capture_output=True, text=True)

    def test_the_package_runs_without_the_build_machines_libomp(self):
        self.build("libomp.dylib")
        run = self.package()
        self.assertEqual(run.returncode, 0, run.stderr)
        unpacked = os.path.join(self.tmp, "unpacked")
        name = "colibri-engine-9.9.9-macos-arm64-metal"
        with tarfile.open(os.path.join(self.dist, name + ".tar.gz")) as tf:
            tf.extractall(unpacked)
        top = os.path.join(unpacked, name)
        for f in ("qwen36", "libomp.dylib"):
            loads = subprocess.run(["otool", "-L", os.path.join(top, f)], check=True,
                                   capture_output=True, text=True).stdout.split("\n", 1)[1]
            self.assertIn("@loader_path/libomp.dylib", loads)
            self.assertNotIn(self.brew, loads)
            self.assertNotIn("/opt/homebrew", loads)
        shutil.rmtree(self.brew)
        subprocess.run([os.path.join(top, "qwen36")], check=True)
        sys.path.insert(0, C_DIR)
        import setup_components
        files = [row["path"] for row in setup_components.verify_package(top)["files"]]
        self.assertIn("libomp.dylib", files)

    def test_another_library_outside_the_system_stops_the_release(self):
        self.build("libother.dylib")
        run = self.package()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("libother.dylib", run.stderr)


if __name__ == "__main__":
    unittest.main()
