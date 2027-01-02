"""MG-7g (micro-slice 6h): the Muse Glimmer serve-engine harness test.

Mirrors test_inkling_stop_serve.py / test_qwen36_prefix_serve.py: spawns the
c/muse_glimmer binary in SERVE=1 mode over the tiny fixture
(tools/make_muse_glimmer_tiny.py, /tmp/mg-tiny52, MG_TINY52 overrides) and
speaks the gateway's byte protocol through prefix_serve_harness.ServeEngine.
The fixture ships no tokenizer.json; ensure_byte_tokenizer() gives it the
one-token-per-byte map serve mode needs, so the generator is untouched.

What the engine level can and cannot pin:
  * the fixture is random-init, so it cannot be coaxed into emitting
    <atem:invoke> markup or reasoning text. What it CAN pin is the channel
    those travel on: the engine emits the model's raw text bytes verbatim --
    no channel splitting, no reformatting. The ATEM tool-call round-trip and
    the reasoning_content split are the gateway's job (openai_server.py's
    parse_muse_glimmer_tool_calls); this test holds the engine to passing
    every byte through untouched, greedily and deterministically.
  * stop ids 200001/200008 are engine-internal (armed from the GGUF's
    eos/eot when no config.json declares them, muse_glimmer.c mg_stops); a
    vocab-100 fixture can never emit them, so they are exercised at the
    protocol level via STOP frames, not by decoding.
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
C_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from prefix_serve_harness import ServeEngine, ensure_byte_tokenizer  # noqa: E402

ENGINE = C_DIR / ("muse_glimmer.exe" if sys.platform == "win32" else "muse_glimmer")
FIXTURE = Path(os.environ.get("MG_TINY52", "/tmp/mg-tiny52"))
SNAP = FIXTURE / "model"        # mg_load() takes SNAP as a directory: gguf.json
                                # names the GGUF, mg_tokenizer() looks for
                                # tokenizer.json beside it

# The golden greedy continuation pinned by tests/test_muse_glimmer_engine.c:
# prompt ids {5,17,42,3,61} -> {98,80,98,7,87,88,6,35} at temperature 0.
# The byte-level tokenizer maps each byte to its own id, so the serve prompt
# is those five bytes and the reply is those eight ids as bytes.
PROMPT = bytes([5, 17, 42, 3, 61])
GOLDEN = bytes([98, 80, 98, 7, 87, 88, 6, 35])
MAXTOK = 8


def ensure_fixture():
    """Regenerate the tiny fixture when missing, as test_muse_glimmer_engine.c does,
    then lay it out the way mg_load() wants: a directory with gguf.json naming
    the GGUF, plus the stop-set config.json (MG-7g scenario c)."""
    if not (FIXTURE / "model.gguf").exists():
        subprocess.run([sys.executable, "tools/make_muse_glimmer_tiny.py",
                        "--out", str(FIXTURE), "--layers", "52", "--seed", "20261022"],
                       cwd=str(C_DIR), check=True, capture_output=True)
    SNAP.mkdir(parents=True, exist_ok=True)
    (SNAP / "gguf.json").write_text(json.dumps({"gguf": "../model.gguf"}))
    # The stop set the engine arms from the config (mg_stops): the model
    # directory declares eos 200001 / eot 200008, never <|eom|>. A vocab-100
    # fixture can never emit them, so the STOP-frame scenarios below exercise
    # the protocol path instead of decoding.
    (SNAP / "config.json").write_text(json.dumps({
        "eos_token_id": 200001, "eot_token_id": 200008}))


def submit(rid, max_tok=MAXTOK, prompt=PROMPT):
    return f"SUBMIT {rid} 0 {len(prompt)} {max_tok} 0 1\n".encode() + prompt + b"\n"


def read_until_done(engine, rid):
    """Read frames until rid's DONE: (DATA payload bytes, DONE fields, ERROR lines)."""
    data, errors = [], []
    while True:
        line = engine.p.stdout.readline()
        if not line:
            raise RuntimeError("engine closed mid-request:\n" + "".join(engine._err)[-2000:])
        text = line.decode("latin-1").rstrip("\n")
        fields = text.split(" ")
        if fields[0] == "DATA":
            data.append(engine.p.stdout.read(int(fields[2])))
            engine.p.stdout.readline()          # the newline after the payload
        elif fields[0] == "ERROR":
            errors.append(text)
        elif fields[0] == "DONE" and fields[1] == rid:
            return b"".join(data), fields, errors


@unittest.skipUnless(ENGINE.exists(), "muse_glimmer is not built")
class MuseGlimmerServeHarnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_fixture()
        ensure_byte_tokenizer(SNAP)

    def spawn(self, **env):
        engine = ServeEngine(ENGINE, [], dict({"SNAP": str(SNAP), "SERVE": "1",
                                               "COLI_TEMP": "0"}, **env))
        self.addCleanup(engine.close)
        return engine

    def test_greedy_round_trip_is_verbatim_and_deterministic(self):
        """The channel ATEM <atem:invoke> markup and reasoning text travel on:
        the engine emits the model's raw bytes untouched, and greedily so."""
        engine = self.spawn()
        engine.p.stdin.write(submit("a"))
        engine.p.stdin.flush()
        got, done, errors = read_until_done(engine, "a")
        self.assertEqual(errors, [])
        self.assertEqual(got, GOLDEN,
                         "the greedy continuation drifted from the C test's golden ids")
        self.assertEqual(done[2], "STAT", done)
        self.assertEqual(int(done[3]), len(GOLDEN), " ".join(done))
        cold = self.spawn()
        cold.p.stdin.write(submit("a"))
        cold.p.stdin.flush()
        again, _, _ = read_until_done(cold, "a")
        self.assertEqual(again, GOLDEN, "greedy output is not deterministic across engines")

    def test_other_ids_and_idle_stops_are_ignored(self):
        """The precondition the STOP scenarios rest on: unrelated ids change nothing."""
        engine = self.spawn()
        engine.p.stdin.write(b"STOP ghost\n" + submit("a") + b"STOP other\n")
        engine.p.stdin.flush()
        got, done, errors = read_until_done(engine, "a")
        self.assertEqual(errors, [])
        self.assertEqual(got, GOLDEN, "an unrelated STOP id truncated the turn")
        self.assertEqual(int(done[3]), len(GOLDEN), " ".join(done))

    def test_stop_frame_ends_the_turn_through_done(self):
        """docs/serve_protocol.md: STOP ends generation through the normal
        successful DONE path. The STOP is written in the same write as the
        SUBMIT, so it is waiting on stdin before the engine's first poll."""
        engine = self.spawn()
        engine.p.stdin.write(submit("s", max_tok=64) + b"STOP s\n")
        engine.p.stdin.flush()
        got, done, errors = read_until_done(engine, "s")
        self.assertEqual(errors, [])
        self.assertLess(len(got), 64, "the STOP frame was not honoured: the turn ran to max_tok")
        self.assertEqual(done[2], "STAT", done)
        # the engine goes on serving after a stopped turn, as a cold engine's
        engine.p.stdin.write(submit("n"))
        engine.p.stdin.flush()
        after, _, _ = read_until_done(engine, "n")
        self.assertEqual(after, GOLDEN)

    def test_mid_turn_submit_is_refused_slot_busy(self):
        """The engine holds one conversation: a SUBMIT arriving mid-turn is
        refused with SLOT_BUSY while the first turn still completes (muse_glimmer.c
        mg_serve_poll)."""
        engine = self.spawn()
        engine.p.stdin.write(submit("a", max_tok=64) + submit("b", max_tok=4))
        engine.p.stdin.flush()
        got, done, errors = read_until_done(engine, "a")
        self.assertTrue(any("SLOT_BUSY" in e for e in errors),
                        f"the mid-turn SUBMIT was not refused: {errors}")
        self.assertEqual(done[2], "STAT", done)


if __name__ == "__main__":
    unittest.main()