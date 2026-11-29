"""prism.hadamard: Prism ML's ternary Bonsai GGUFs (Ternary-Bonsai-2-27B) store every matrix in a
rotated basis, W A^-1 with A(x) = H (D x) along the input (D a sign vector a width, H a normalized
Sylvester Walsh-Hadamard transform on blocks of 1024), and the embedding's rows A(e); the file says so
in prism.hadamard.* and a runtime must rotate the activations to match or the model gives noise.

Small qwen35 dense GGUFs of the same seed and the same float32 weights, one plain and the others
rotated with the metadata (blocks of 64 here): the engine gives the plain file's tokens on the rotated
ones and names the rotation, also with gdn_v_grouped (ssm_out's columns in value heads grouped by key
head while the rest stays tiled, as Ternary-Bonsai-2-27B ships it), and with version 2's head tied to
the rotated embedding (the small Ternary-Bonsai-2 models). The rotated weights without the
metadata give other tokens, so the rotation is what the test sees. A file whose rotation the engine
does not implement is refused.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / ("qwen36.exe" if sys.platform == "win32" else "qwen36")
sys.path.insert(0, str(HERE / "tests"))
sys.path.insert(0, str(HERE))
try:
    import numpy as np
    import gguf  # noqa: F401
    from test_gguf_import import write_model, H
except ImportError:  # pragma: no cover
    write_model = None

PROMPT = [5, 6, 7, 8, 9, 10]
GEN = 12
NOTE = "[gguf] prism.hadamard:"


@unittest.skipUnless(ENGINE.exists(), "qwen36 is not built")
@unittest.skipUnless(write_model is not None, "the gguf package is not installed")
class PrismHadamardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="q36_prism_hd_"))
        signs = np.where(np.random.default_rng(7).random(H) < 0.5, -1.0, 1.0)
        cls.models = {}
        for name, hd in (("plain", None), ("plain_tied", None), ("tied", {"block": 64, "signs": signs, "grouped": True}),
                         ("rotated", {"block": 64, "signs": signs}),
                         ("grouped", {"block": 64, "signs": signs, "grouped": True}),
                         ("bare", {"block": 64, "signs": signs, "no_meta": True}),
                         ("unknown", {"block": 64, "signs": signs})):
            gg = cls.tmp / name / f"{name}.gguf"
            gg.parent.mkdir()
            write_model(gg, np.random.default_rng(31), dense=True, as_f32=True, hd=hd, tied="tied" in name)
            if name == "unknown":   # the same file, its transform renamed: a rotation the engine does not know
                data = gg.read_bytes().replace(b"normalized-sylvester-walsh-hadamard", b"normalized-sylvester-walsh-hadamarX")
                gg.write_bytes(data)
            out = cls.tmp / f"{name}.colibri"
            r = subprocess.run([sys.executable, str(HERE / "tools" / "gguf_import.py"), str(gg), str(out)],
                               capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("import failed:\n" + r.stdout + r.stderr)
            cls.models[name] = out

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_engine(self, model, **env):
        """(tokens, the log, the exit status) of one run on PROMPT"""
        ref = model / "ref.json"
        ref.write_text(json.dumps({"prompt_ids": PROMPT, "full_ids": PROMPT + [0] * GEN}))
        e = dict(os.environ, SNAP=str(model), OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1", USAGE_SAVE="0",
                 COLI_CUDA="0", COLI_VULKAN="0", COLI_LOOKUP="0", Q36_MTP="0")
        e.update(env)
        r = subprocess.run([str(ENGINE), "2", "8", str(ref)], env=e, capture_output=True, text=True,
                           errors="replace", timeout=300)
        log = r.stdout + r.stderr
        tokens = re.findall(r"^C engine : (.*?)(?: +Text|$)", log, re.M)
        return (tokens[-1].split() if tokens else None), log, r.returncode

    def test_the_rotated_file_gives_the_plain_files_tokens(self):
        plain, plog, _ = self.run_engine(self.models["plain"])
        self.assertTrue(plain and len(plain) == GEN, plog[-2000:])
        self.assertNotIn(NOTE, plog)
        got, log, _ = self.run_engine(self.models["rotated"])
        self.assertIn(NOTE, log, log[-2000:])
        self.assertRegex(log, r"prism\.hadamard: \d+ matrices in a rotated basis \(blocks of 64, 1 sign vectors, "
                              r"the embedding's rows rotated back\)")
        self.assertEqual(got, plain, "the rotated file's tokens differ from the plain file's")

    def test_grouped_value_heads_into_ssm_out(self):
        plain, _, _ = self.run_engine(self.models["plain"])
        got, log, _ = self.run_engine(self.models["grouped"])
        self.assertIn("ssm_out's value heads grouped", log, log[-2000:])
        self.assertEqual(got, plain, "gdn_v_grouped: the tokens differ from the plain file's")

    def test_version_2_ties_the_head_to_the_rotated_embedding(self):
        plain, plog, _ = self.run_engine(self.models["plain_tied"])
        self.assertTrue(plain and len(plain) == GEN, plog[-2000:])
        got, log, _ = self.run_engine(self.models["tied"])
        self.assertIn("the head tied to it", log, log[-2000:])
        self.assertEqual(got, plain, "version 2: the tokens differ from the plain tied file's")

    def test_without_the_metadata_the_rotated_weights_are_other_tokens(self):
        plain, _, _ = self.run_engine(self.models["plain"])
        got, log, _ = self.run_engine(self.models["bare"])
        self.assertNotIn(NOTE, log)
        self.assertNotEqual(got, plain, "the rotated weights read plainly gave the plain tokens: the test cannot see the rotation")

    def test_a_rotation_the_engine_does_not_implement_is_refused(self):
        got, log, status = self.run_engine(self.models["unknown"])
        self.assertNotEqual(status, 0)
        self.assertIn("a prism.hadamard rotation this engine does not implement", log, log[-2000:])
        self.assertIsNone(got)


if __name__ == "__main__":
    unittest.main()
