"""Muse Glimmer on GGUF containers chosen by someone else.

Port of test_glm53_hostile_weights.py to the muse_glimmer engine: the five
corruption variants tools/make_muse_glimmer_hostile.py writes (nan_weights,
truncated_gguf, wrong_shape, kv_overflow, bad_magic) must each be refused
cleanly — a non-zero exit with an error on stderr, never a signal death, an
ASAN report, or a hang. The engine's load path (gguf.h header/size validation,
mg_need2 exact-dim refusal, geometry sanity bounds) is what stops these; the
glm53 sibling shows the same classes (short f32 tensor, matrix one row off,
count-field inconsistency) were once heap over-reads.

Fixtures are generated once per class (setUpClass) into a temp directory; the
engine is invoked the way the D3a smoke test does, over the CLI:

    cd c && python3 -m pytest tests/test_muse_glimmer_hostile_weights.py -q
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
C_DIR = HERE.parent
sys.path.insert(0, str(C_DIR / "tools"))

ENGINE = C_DIR / ("muse_glimmer.exe" if sys.platform == "win32" else "muse_glimmer")
VARIANTS = ("nan_weights", "truncated_gguf", "wrong_shape", "kv_overflow", "bad_magic")
SANITIZER = ("ERROR: AddressSanitizer", "runtime error:")
TIMEOUT = 60


def generate_fixtures(root):
    """Run the hostile generator once; return {variant: fixture dir}."""
    subprocess.run([sys.executable, str(C_DIR / "tools" / "make_muse_glimmer_hostile.py"),
                    "--out", str(root), "--variant", "all", "--layers", "2"],
                   check=True, capture_output=True, cwd=str(C_DIR))
    return {name: root / name for name in VARIANTS}


def run_engine(fixture_dir):
    """One CLI turn over a hostile fixture; short prompt, --ngen 4."""
    return subprocess.run([str(ENGINE), str(fixture_dir), "abc", "--ngen", "4"],
                          capture_output=True, text=True, errors="replace",
                          timeout=TIMEOUT, env={**os.environ})


@unittest.skipUnless(ENGINE.exists(), "muse_glimmer engine is not built")
class MuseGlimmerHostileWeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="mg-hostile-")
        cls.fixtures = generate_fixtures(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def assertRefusedCleanly(self, fixture_dir):
        result = run_engine(fixture_dir)
        self.assertGreaterEqual(result.returncode, 0,
                                "engine died on a signal, not a clean refusal:\n"
                                + result.stderr[-4000:])
        self.assertNotEqual(result.returncode, 0,
                            "hostile fixture accepted:\n" + result.stdout[-2000:])
        for marker in SANITIZER:
            self.assertNotIn(marker, result.stderr, result.stderr[-4000:])
        self.assertTrue(result.stderr.strip(),
                        "non-zero exit with no error on stderr")

    def test_nan_weights_is_refused_or_degrades_without_crashing(self):
        self.assertRefusedCleanly(self.fixtures["nan_weights"])

    def test_truncated_gguf_is_refused_at_load(self):
        self.assertRefusedCleanly(self.fixtures["truncated_gguf"])

    def test_wrong_shape_matrix_is_refused_at_load(self):
        self.assertRefusedCleanly(self.fixtures["wrong_shape"])

    def test_kv_overflow_tensor_count_is_refused_at_load(self):
        self.assertRefusedCleanly(self.fixtures["kv_overflow"])

    def test_bad_magic_is_rejected_as_not_a_gguf(self):
        self.assertRefusedCleanly(self.fixtures["bad_magic"])


if __name__ == "__main__":
    unittest.main()