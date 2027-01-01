"""NemoChonk's experts read from copies of the model on other drives (COLI_MODEL_MIRROR, nemochonk.c's nc_mirror): the
drive an expert comes from changes no logit, a copy with files missing or of another size serves what it can, and the
experts said to be read from a copy are: changing them there changes the answer.

The model is test_nemochonk_prefix_store.py's. NC_TEST_CUDA=1 runs it on the card of an engine built with CUDA=1.
"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_nemochonk_prefix_store import CUDA, ENGINE, write_model  # noqa: E402

SHARD = "model-00001-of-00001.safetensors"
IDS = ",".join(str(1 + 37 * i % 300) for i in range(24))


@unittest.skipUnless(ENGINE.exists(), "nemochonk is not built")
class NemochonkMirror(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="nemochonkmir_"))
        cls.model = cls.tmp / "model"
        cls.model.mkdir()
        write_model(cls.model)
        cls.plain, _ = cls.run1()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def run1(cls, *copies, **env):
        base = dict(os.environ, OMP_NUM_THREADS="2", NC_NO_USAGE_SAVE="1", NC_Q8="0", COLI_DISK_WEIGHTS=",".join("1" * (len(copies) + 1)))
        base.pop("COLI_MODEL_MIRROR", None)
        if copies:
            base["COLI_MODEL_MIRROR"] = ";".join(str(c) for c in copies)
        base.update(env)
        r = subprocess.run([ENGINE, "--model", cls.model, "--ids", IDS, "-n", "8", "--top", "5"] + (["--cuda", "--cache-gb", "0.05"] if CUDA else []),
                           env=base, capture_output=True, text=True, errors="replace", check=True, timeout=120)
        return [line for line in r.stdout.splitlines() if "] top:" in line], r.stderr

    def copy(self, name):
        d = self.tmp / name
        d.mkdir()
        shutil.copy(self.model / SHARD, d)
        return d

    def moved(self, err):
        m = re.search(r"\[NC MIRROR\] (\d+) of (\d+) experts read from the copies", err)
        return int(m[1]) / int(m[2]) if m else 0

    def test_the_same_logits_from_two_and_three_drives(self):
        a, b = self.copy("a"), self.copy("b")
        self.assertTrue(self.plain)
        for copies, share in (((a,), 1 / 2), ((a, b), 2 / 3)):
            with self.subTest(copies=len(copies)):
                got, err = self.run1(*copies)
                self.assertEqual(got, self.plain)
                self.assertAlmostEqual(self.moved(err), share, delta=0.06)

    def test_weights(self):
        got, err = self.run1(self.copy("w"), COLI_DISK_WEIGHTS="3,1")
        self.assertEqual(got, self.plain)
        self.assertAlmostEqual(self.moved(err), 1 / 4, delta=0.06)

    def test_a_copy_that_does_not_fit_is_left_alone(self):
        short, empty = self.copy("short"), self.tmp / "empty"
        empty.mkdir()
        with open(short / SHARD, "r+b") as f:
            f.truncate((self.model / SHARD).stat().st_size - 4096)
        got, err = self.run1(short, empty)
        self.assertEqual(got, self.plain)
        self.assertIn("no usable mirror", err)

    def test_the_experts_come_from_the_copy(self):
        d = self.copy("other")
        with open(d / SHARD, "r+b") as f:
            n, = struct.unpack("<Q", f.read(8))
            for name, t in json.loads(f.read(n)).items():
                if re.search(r"experts\.\d+\.w1\.weight$", name):
                    a, b = t["data_offsets"]
                    f.seek(8 + n + a)
                    f.write(bytes(b - a))
        got, err = self.run1(d)
        self.assertGreater(self.moved(err), 0.4)
        self.assertNotEqual(got, self.plain)


if __name__ == "__main__":
    unittest.main()
