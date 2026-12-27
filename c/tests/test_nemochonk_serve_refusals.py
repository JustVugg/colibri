"""NemoChonk's serve loop on what it refuses (#3568, #3578), against the random model of
test_nemochonk_prefix_store (the engine's own container, written with the standard library):
- NC_DSA_TOPK must be a count (0 = full attention): a negative one read keys before the indexer's cache;
- CONTEXT_EXCEEDED names the prompt's whole count, not where the encode stopped (ctx + 1);
- a picture waits for its own request only: a request refused with it, or another request, drops it, so the next
  request reads no picture it did not send. The fixture's mmproj.gguf is empty: an engine that took a picture to
  a later request would try to load the tower there and refuse that request.
"""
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
from prefix_serve_harness import ServeEngine  # noqa: E402
from test_nemochonk_prefix_store import ENGINE, write_model  # noqa: E402


@unittest.skipUnless(ENGINE.exists(), "nemochonk is not built")
class NemochonkRefusals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="nemochonkrf_"))
        write_model(cls.dir)
        (cls.dir / "mmproj.gguf").write_bytes(b"")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def cli(self, topk):
        return subprocess.run([ENGINE, "--model", self.dir, "--ids", "1,50,60", "-n", "1", "--top", "3"],
                              env=dict(os.environ, OMP_NUM_THREADS="2", NC_NO_USAGE_SAVE="1", NC_DSA_TOPK=topk),
                              capture_output=True, text=True, timeout=120)

    def test_dsa_topk_is_a_count(self):
        for bad in ("-1", "-2", "abc", "4x"):
            with self.subTest(topk=bad):
                run = self.cli(bad)
                self.assertEqual(run.returncode, 2, run.stderr[-400:])
                self.assertIn("NC_DSA_TOPK=", run.stderr)
        for good in ("0", "2"):
            with self.subTest(topk=good):
                run = self.cli(good)
                self.assertEqual(run.returncode, 0, run.stderr[-400:])
                self.assertIn("[0] top:", run.stdout)

    def serve(self):
        e = ServeEngine(ENGINE, ["8"], {"SNAP": str(self.dir), "SERVE": "1", "CTX": "64", "OMP_NUM_THREADS": "2",
                                        "NC_NO_USAGE_SAVE": "1", "COLI_CUDA": "0"}, log_prefix=False)
        self.addCleanup(e.close)
        return e

    def refused(self, e, rid, prompt):
        with self.assertRaises(RuntimeError) as caught:
            e.ask(rid, prompt)
        return str(caught.exception)

    def test_context_exceeded_counts_the_whole_prompt(self):
        e = self.serve()
        prompt = bytes(range(97, 123)) * 6                     # 156 bytes: more than CTX=64 of tokens
        said = self.refused(e, "1", prompt)
        got = int(re.search(r"prompt_tokens=(\d+)", said).group(1))
        self.assertGreater(got, 65, f"the count stopped where the encode did: {said}")
        longer = self.refused(e, "2", prompt * 2)
        self.assertGreater(int(re.search(r"prompt_tokens=(\d+)", longer).group(1)), got)

    def image(self, e, rid):
        pixels = struct.pack("<4f", 0.1, 0.2, 0.3, 0.4)
        e.p.stdin.write(f"IMAGE {rid} {len(pixels)} 1 1\n".encode() + pixels + b"\n")
        e.p.stdin.flush()

    def test_a_refused_request_s_picture_is_not_the_next_one_s(self):
        e = self.serve()
        self.image(e, "1")
        self.assertIn("CONTEXT_EXCEEDED", self.refused(e, "1", b"x" * 200))
        e.ask("2", b"hello", max_tok=2)                         # no picture: it reads the text alone
        self.image(e, "3")
        e.ask("4", b"hello", max_tok=2)                         # another request's picture is not this one's
        self.assertIn("the picture of request 3 dropped", e.close())


if __name__ == "__main__":
    unittest.main()
