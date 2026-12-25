import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_nemochonk_prefix_store import ENGINE, GPU, Fixture, Q1, Q2, chat, logits, ntok

# DONE <id> STAT <tokens> <tok_s> <hit_pct> <rss_gb> <prompt_tokens> <length_limited>
STAT_TAG = 2
TOKEN_COUNT = 3
LENGTH_LIMITED = 8


def make_submit(rid, prompt, max_tok=16):
    """Build a greedy SUBMIT frame for slot 0."""
    return f"SUBMIT {rid} 0 {len(prompt)} {max_tok} 0 1\n".encode() + prompt + b"\n"


def read_done(engine, rid, control=None):
    """Collect generated output until DONE, optionally sending a control
    frame after the first DATA chunk arrives.
    """
    chunks = []
    sent = False
    while True:
        line = engine.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited:\n" + "".join(engine._err)[-2000:])
        txt = line.decode("latin-1").rstrip("\n")
        parts = txt.split(" ")
        if parts[0] == "DATA":
            chunk = engine.p.stdout.read(int(parts[2]))
            engine.p.stdout.readline()
            chunks.append(chunk)
            if control and not sent:
                sent = True
                engine.p.stdin.write(control)
                engine.p.stdin.flush()
        elif parts[0] == "ERROR":
            raise AssertionError(txt)
        elif parts[0] == "DONE" and parts[1] == rid:
            return b"".join(chunks), parts


@unittest.skipUnless(ENGINE.exists(), "nemochonk not built")
class NemochonkStopTest(Fixture, unittest.TestCase):
    def spawn(self, **env):
        env.setdefault("COLI_PREFIX_STORE", "0")
        return super().spawn(**env)

    def test_stop_after_done(self):
        engine = self.spawn()
        prompt1 = chat(Q1)
        prompt2 = chat(Q2)

        # Idle STOP before any request and late STOP after DONE should be ignored.
        engine.p.stdin.write(b"STOP idle\n" + make_submit("1", prompt1, 8))
        engine.p.stdin.flush()
        out1, done1 = read_done(engine, "1")
        self.assertEqual(done1[STAT_TAG], "STAT")
        self.assertEqual((int(done1[TOKEN_COUNT]), done1[LENGTH_LIMITED]), (8, "1"))

        engine.p.stdin.write(b"STOP 1\n" + make_submit("2", prompt2, 8))
        engine.p.stdin.flush()
        out2, done2 = read_done(engine, "2")
        self.assertEqual(done2[STAT_TAG], "STAT")
        self.assertEqual((int(done2[TOKEN_COUNT]), done2[LENGTH_LIMITED]), (8, "1"))
        engine.close()

        reference1 = self.spawn()
        self.assertEqual(out1, reference1.ask("1", prompt1, max_tok=8))
        reference1.close()

        reference2 = self.spawn()
        self.assertEqual(out2, reference2.ask("2", prompt2, max_tok=8))
        reference2.close()

    def test_stop_wrong_id(self):
        engine = self.spawn()
        prompt1 = chat(Q1)
        prompt2 = chat(Q2)

        # A STOP targeting another request id must not interrupt the active request.
        engine.p.stdin.write(make_submit("1", prompt1, 8) + b"STOP other\n")
        engine.p.stdin.flush()
        out1, done1 = read_done(engine, "1")
        self.assertEqual((int(done1[TOKEN_COUNT]), done1[LENGTH_LIMITED]), (8, "1"))

        out2 = engine.ask("2", prompt2, max_tok=4)
        engine.close()

        reference1 = self.spawn()
        self.assertEqual(out1, reference1.ask("1", prompt1, max_tok=8))
        reference1.close()

        reference2 = self.spawn()
        self.assertEqual(out2, reference2.ask("2", prompt2, max_tok=4))
        reference2.close()

    def test_stop_during_decode(self):
        engine = self.spawn()
        prompt = chat(Q1)

        engine.p.stdin.write(make_submit("1", prompt, 256))
        engine.p.stdin.flush()
        partial, done1 = read_done(engine, "1", control=b"STOP 1\n")
        generated = int(done1[TOKEN_COUNT])
        self.assertGreaterEqual(generated, 1)
        self.assertLess(generated, 256)
        self.assertEqual(done1[LENGTH_LIMITED], "0")

        followup = prompt + partial + b" next"
        out2 = engine.ask("2", followup, max_tok=8)
        log = engine.close()

        # STOP should preserve both the prompt and generated tokens in KV/GDP state.
        reused = [int(x) for x in re.findall(r"\[PREFIX\] reusing (\d+) of", log)]
        self.assertTrue(reused, log)
        self.assertEqual(reused[0], ntok(prompt) + generated, log)

        reference = self.spawn()
        ref_out = reference.ask("1", followup, max_tok=8)
        ref_log = reference.close()
        self.assertEqual(out2, ref_out)
        # Reused state after STOP must produce the same logits as a fresh read. The card reads a
        # fresh prompt in chunks and the stopped one a token at a time, which moves the last bits.
        got, want = logits(log, 1), logits(ref_log, 0)
        self.assertTrue(want)
        if not GPU:
            self.assertEqual(got, want)
        self.assertEqual([r[0][0] for r in got], [r[0][0] for r in want])
        for g, w in zip(got, want):
            self.assertAlmostEqual(g[0][1], w[0][1], delta=0.05)

    def test_stop_after_wrong_id(self):
        engine = self.spawn()
        prompt = chat(Q1)

        # Queued control frames must be drained so a mismatched STOP does not hide a valid one.
        engine.p.stdin.write(make_submit("1", prompt, 16) + b"STOP other\nSTOP 1\n")
        engine.p.stdin.flush()
        out1, done1 = read_done(engine, "1")
        self.assertEqual(out1, b"")
        self.assertEqual((int(done1[TOKEN_COUNT]), done1[LENGTH_LIMITED]), (0, "0"))

        out2 = engine.ask("2", prompt, max_tok=8)
        log = engine.close()

        reference = self.spawn()
        ref_out = reference.ask("1", prompt, max_tok=8)
        ref_log = reference.close()
        self.assertEqual(out2, ref_out)
        self.assertEqual(logits(log, 1), logits(ref_log, 0))

    def test_stop_during_prefill(self):
        engine = self.spawn()
        prompt = chat(Q1)

        engine.p.stdin.write(make_submit("1", prompt, 16) + b"STOP 1\n")
        engine.p.stdin.flush()
        out1, done1 = read_done(engine, "1")
        self.assertEqual(out1, b"")
        self.assertEqual((int(done1[TOKEN_COUNT]), done1[LENGTH_LIMITED]), (0, "0"))

        out2 = engine.ask("2", prompt, max_tok=8)
        log = engine.close()

        reference = self.spawn()
        ref_out = reference.ask("1", prompt, max_tok=8)
        ref_log = reference.close()
        self.assertEqual(out2, ref_out)
        # Partial prefill interrupted by STOP must not affect subsequent predictions.
        self.assertEqual(logits(log, 1), logits(ref_log, 0))

    def test_cancel_during_decode(self):
        engine = self.spawn()
        prompt = chat(Q1)

        engine.p.stdin.write(make_submit("1", prompt, 256))
        engine.p.stdin.flush()
        partial, done1 = read_done(engine, "1", control=b"CANCEL 1\n")
        generated = int(done1[TOKEN_COUNT])
        self.assertGreaterEqual(generated, 1)
        self.assertLess(generated, 256)
        self.assertEqual(done1[LENGTH_LIMITED], "0")

        followup = prompt + partial + b" next"
        out2 = engine.ask("2", followup, max_tok=8)
        log = engine.close()

        # CANCEL should discard the interrupted request's cached prefix.
        self.assertNotIn("[PREFIX] reusing", log)
        reference = self.spawn()
        ref_out = reference.ask("1", followup, max_tok=8)
        ref_log = reference.close()
        self.assertEqual(out2, ref_out)
        self.assertEqual(logits(log, 1), logits(ref_log, 0))

    def test_cancel_during_prefill(self):
        engine = self.spawn()
        prompt = chat(Q1)

        engine.p.stdin.write(make_submit("1", prompt, 16) + b"CANCEL 1\n")
        engine.p.stdin.flush()
        out1, done1 = read_done(engine, "1")
        self.assertEqual(out1, b"")
        self.assertEqual((int(done1[TOKEN_COUNT]), done1[LENGTH_LIMITED]), (0, "0"))

        out2 = engine.ask("2", prompt, max_tok=8)
        log = engine.close()

        reference = self.spawn()
        ref_out = reference.ask("1", prompt, max_tok=8)
        ref_log = reference.close()
        self.assertEqual(out2, ref_out)
        self.assertEqual(logits(log, 1), logits(ref_log, 0))


if __name__ == "__main__":
    unittest.main()
