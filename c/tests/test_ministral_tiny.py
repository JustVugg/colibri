"""The built ministral engine on the generated tiny checkpoint: the same tokens and
logits as transformers (ministral_tiny/ref.json), and one request through serve mode.

Standard library only, so it runs on Linux, macOS and Windows. COLI_MINISTRAL_BIN names
another binary (a cross build, say). Skipped when the engine is not built.
"""
import array
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "tools"))
import make_ministral_tiny  # noqa: E402

ENGINE = os.environ.get("COLI_MINISTRAL_BIN") or str(
    HERE / ("ministral.exe" if sys.platform == "win32" else "ministral"))


@unittest.skipUnless(os.path.isfile(ENGINE), "ministral is not built (make ministral)")
class MinistralTiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model = Path(cls.tmp.name) / "model"
        make_ministral_tiny.write(cls.model)
        cls.ref = json.loads((HERE / "ministral_tiny" / "ref.json").read_text(encoding="utf-8"))
        cls.ids = " ".join(map(str, cls.ref["prompt"]))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_engine(self, *args):
        result = subprocess.run([ENGINE, str(self.model), *args], capture_output=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
        return result.stdout

    def test_greedy_tokens_match_the_reference(self):
        for chunk in ("32", "1"):
            out = self.run_engine("--ids", self.ids, "-n", "16", "--print-ids", "--chunk", chunk)
            got = [int(x) for x in out.split()]
            want = self.ref["greedy"]
            if 257 in want:                      # </s> ends the reply
                want = want[:want.index(257)]
            self.assertEqual(got, want)

    def test_logits_match_the_reference(self):
        dump = Path(self.tmp.name) / "logits.bin"
        self.run_engine("--ids", self.ids, "--dump-logits", str(dump))
        values = array.array("f", dump.read_bytes())
        if sys.byteorder == "big":
            values.byteswap()
        vocab = make_ministral_tiny.VOCAB
        self.assertEqual(len(values), len(self.ref["prompt"]) * vocab)
        last = values[-vocab:]
        for token, want in self.ref["top_logits"].items():
            self.assertAlmostEqual(last[int(token)], want, delta=2e-3)

    def test_serve_mode_accepts_before_it_reads(self):
        prompt = b"hello there"
        env = dict(os.environ, SERVE="1", SNAP=str(self.model), CTX="128")
        frame = b"SUBMIT 7 0 %d 2 0 1\n%s\n" % (len(prompt), prompt)
        result = subprocess.run([ENGINE], input=frame, env=env, capture_output=True, timeout=300)
        lines = result.stdout.split(b"\n")
        accept = next(i for i, line in enumerate(lines) if line.startswith(b"ACCEPT 7 "))
        self.assertLess(accept, next(i for i, line in enumerate(lines) if line.startswith((b"DATA 7", b"DONE 7"))))

    def test_serve_mode_answers_a_request(self):
        env = dict(os.environ, SERVE="1", SNAP=str(self.model), CTX="256")
        prompt = b"<s>[INST]hi[/INST]"
        frames = b"SUBMIT 1 0 %d 4 0 1\n%s\n" % (len(prompt), prompt)
        result = subprocess.run([ENGINE], input=frames, env=env, capture_output=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
        self.assertIn(b"\x01\x01READY\x01\x01", result.stdout)
        self.assertIn(b"DONE 1 ", result.stdout)
        self.assertNotIn(b"ERROR ", result.stdout)


if __name__ == "__main__":
    unittest.main()
