"""A Muse Glimmer prompt longer than MG_MAXT is a CONTEXT_EXCEEDED frame, not a crash.

Port of test_glm53_context_exceeded.py: the engine's serve loop writes
`ERROR <id> CONTEXT_EXCEEDED prompt_tokens=.. requested=.. capacity=..`
(muse_glimmer.c mg_serve_submit, the mg_budget < 0 path — the glm53 #506
shape), and a prompt that fits is still served. The gateway's 400 mapping
(openai_server._engine_error) is the glm53 test's second assertion; it is
skipped here because the tiny fixture's byte tokenizer is a test-harness
addition (prefix_serve_harness.ensure_byte_tokenizer) the gateway mapping
does not depend on — the frame itself is what this engine-level port pins.

Harness: the tiny fixture (tools/make_muse_glimmer_tiny.py, same seed as
test_muse_glimmer_serve_harness.py) laid out the way mg_load() wants, with
MG_MAXT clamped to its 512 floor so an over-long prompt trips the budget
path without generating a huge fixture.

    cd c && python3 -m pytest tests/test_muse_glimmer_context_exceeded.py -q
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
C_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from prefix_serve_harness import ensure_byte_tokenizer  # noqa: E402

ENGINE = C_DIR / ("muse_glimmer.exe" if sys.platform == "win32" else "muse_glimmer")
MAXT = 512          # MG_MAXT's clamp floor (muse_glimmer.c: clamped 512..131072)
MAX_TOKENS = 4
TIMEOUT = 60


def build_fixture(root):
    """The tiny GGUF + the mg_load() directory layout + the byte tokenizer."""
    subprocess.run([sys.executable, str(C_DIR / "tools" / "make_muse_glimmer_tiny.py"),
                    "--out", str(root), "--layers", "52", "--seed", "20261022"],
                   check=True, capture_output=True, cwd=str(C_DIR))
    snap = root / "model"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "gguf.json").write_text(json.dumps({"gguf": "../model.gguf"}))
    ensure_byte_tokenizer(snap)
    return snap


def serve_turn(snap, prompt):
    """Submit one prompt in serve mode; return the line that ends the turn."""
    environment = {**os.environ, "SNAP": str(snap), "SERVE": "1", "MG_MAXT": str(MAXT)}
    process = subprocess.Popen([str(ENGINE)], env=environment,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, bufsize=0)
    try:
        while b"READY" not in (line := process.stdout.readline()):
            if not line:
                raise AssertionError("the engine exited before READY")
        process.stdin.write(f"SUBMIT 7 0 {len(prompt)} {MAX_TOKENS} 0 1\n".encode()
                            + prompt + b"\n")
        process.stdin.flush()
        for _ in range(400):
            line = process.stdout.readline()
            if not line:
                raise AssertionError("the engine closed the stream mid-turn")
            text = line.decode("latin-1").rstrip("\n")
            if text.startswith("DATA "):
                process.stdout.read(int(text.split()[2]))
                process.stdout.readline()
            elif text.startswith(("ERROR ", "DONE ")):
                return text
        raise AssertionError("no ERROR or DONE within 400 lines")
    finally:
        process.stdin.close()
        try:
            process.wait(TIMEOUT)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()


@unittest.skipUnless(ENGINE.exists(), "muse_glimmer engine is not built")
class MuseGlimmerContextExceededTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="mg-ctx-")
        cls.snap = build_fixture(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    OVER_LONG = b"abc" * 400            # 1200 bytes; the byte tokenizer maps
                                        # each byte to its own id, so 1200 > MAXT

    def test_an_over_long_prompt_is_refused_with_the_context_frame(self):
        fields = serve_turn(self.snap, self.OVER_LONG).split()
        self.assertEqual(fields[:3], ["ERROR", "7", "CONTEXT_EXCEEDED"], fields)
        numbers = dict(field.split("=", 1) for field in fields[3:])
        self.assertEqual(set(numbers), {"prompt_tokens", "requested", "capacity"})
        # The encoder stops at the session size, so the count is a lower bound.
        self.assertGreaterEqual(int(numbers["prompt_tokens"]), MAXT)
        self.assertEqual(numbers["requested"], str(MAX_TOKENS))
        self.assertEqual(numbers["capacity"], str(MAXT))

    def test_a_prompt_that_fits_is_still_served(self):
        self.assertTrue(serve_turn(self.snap, b"abc").startswith("DONE 7 "))


if __name__ == "__main__":
    unittest.main()