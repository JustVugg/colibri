"""#3368: Inkling serve honours STOP <id> (docs/serve_protocol.md: STOP ends generation
through the normal successful DONE path).

The gateway sends STOP once a client's stop sequence matches and then waits for DONE. The
engine used to read the frame and drop it, decoding on to max_tokens while the response, the
admission and the slot were held. Each scenario writes the STOP in the same write as its
SUBMIT, so it is waiting on stdin before the engine's first check: no race with a fast host.

Runs on the tiny random-init fixture (tools/make_tiny_inkling.py, INKLING_TINY), as
tests/test_inkling_prefix_serve.py does.
"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_serve_harness import ServeEngine  # noqa: E402
from test_inkling_prefix_serve import ENGINE, FIXTURE, ensure_tokenizer  # noqa: E402

PROMPT = b"The capital of France is"
MAXTOK = 8


def run(engine, frames, rid):
    """Writes the frames and reads to rid's DONE or ERROR: (DATA frames, that last line)."""
    engine.p.stdin.write(frames)
    engine.p.stdin.flush()
    data = 0
    while True:
        line = engine.p.stdout.readline()
        if not line:
            raise RuntimeError("engine closed mid-request:\n" + "".join(engine._err)[-2000:])
        text = line.decode("latin-1").rstrip("\n")
        fields = text.split(" ")
        if fields[0] == "DATA":
            engine.p.stdout.read(int(fields[2]))
            engine.p.stdout.readline()
            data += 1
        elif fields[0] == "ERROR":
            raise AssertionError(f"unexpected {text}")
        elif fields[0] == "DONE" and fields[1] == rid:
            return data, fields


def submit(rid, max_tok=MAXTOK, prompt=PROMPT):
    return f"SUBMIT {rid} 0 {len(prompt)} {max_tok} 0 1\n".encode() + prompt + b"\n"


@unittest.skipUnless(ENGINE.exists(), "inkling is not built")
@unittest.skipUnless((FIXTURE / "config.json").exists(),
                     "tiny inkling fixture is absent (tools/make_tiny_inkling.py)")
class InklingStopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_tokenizer(FIXTURE)

    def spawn(self, **env):
        engine = ServeEngine(ENGINE, ["8"], dict({"SNAP": str(FIXTURE), "SERVE": "1"}, **env))
        self.addCleanup(engine.close)
        return engine

    def assert_done(self, fields, emitted, limited):
        # DONE <id> STAT <emitted> <tok_s> <hit_pct> <rss_gb> <prompt_tokens> <length_limited>
        self.assertEqual(fields[2], "STAT", fields)
        self.assertEqual((int(fields[3]), fields[8]), (emitted, str(limited)), " ".join(fields))

    def test_other_ids_and_idle_stops_are_ignored(self):
        """The precondition the other scenarios rest on: this prompt decodes MAXTOK tokens."""
        for env in ({}, {"KV_SLOTS": "2"}):
            with self.subTest(**env):
                engine = self.spawn(**env)
                data, done = run(engine, b"STOP ghost\n" + submit("a") + b"STOP other\n", "a")
                self.assertEqual(data, MAXTOK)
                self.assert_done(done, MAXTOK, 1)

    def test_stop_while_decoding_ends_the_turn_through_done(self):
        # the prompt's poll held back past the prompt, so the decode loop reads the STOP
        engine = self.spawn(COLI_PROMPT_BREAK_AFTER="1000000")
        data, done = run(engine, submit("s", max_tok=64) + b"STOP s\n", "s")
        self.assertEqual(data, 1, "the STOP was read after the first token, not honoured")
        self.assert_done(done, 1, 0)

    def test_stop_while_the_prompt_is_read_ends_the_turn_through_done(self):
        engine = self.spawn()
        data, done = run(engine, submit("s", max_tok=64) + b"STOP s\n", "s")
        self.assertEqual(data, 0)
        self.assert_done(done, 0, 0)
        # the engine goes on, its next turn as a cold engine's
        after = engine.ask("n", PROMPT + b" and Spain's", max_tok=4)
        self.assertIn("[PREFIX] stopped while reading the prompt", engine.close())
        self.assertEqual(after, self.spawn().ask("n", PROMPT + b" and Spain's", max_tok=4))

    def test_stop_under_kv_slots_ends_the_turn_through_done(self):
        engine = self.spawn(KV_SLOTS="2")
        data, done = run(engine, submit("s", max_tok=64) + b"STOP s\n", "s")
        self.assertEqual(data, 0)
        self.assert_done(done, 0, 0)
        data, done = run(engine, submit("t"), "t")   # the slot is free again
        self.assert_done(done, MAXTOK, 1)


if __name__ == "__main__":
    unittest.main()
