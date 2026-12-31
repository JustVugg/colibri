"""KV prefix reuse on DeepSeek V4.1: the shared contract, against the tiny fixture.

V4.1 is the hardest case in the tree and the reason the contract is worth having.
A turn here does not build one tensor: it builds a window ring per layer with its
own position map, a compressed KV and index-key cache whose slot is position over
the compression ratio, the compressor's partial group, and the engram history.
All of them are position-indexed and append-only, which is exactly why reuse is
sound -- a state that stopped at position P is the state at P -- and also why a
wrong reuse length would corrupt five things at once, silently.

Speculative decoding (DSpark) is on by default here and rolls the caches back to
the last draft that verified. The record follows that rollback, so what it claims
is what the caches hold. Its acceptance rate may differ between a warm and a cold
engine; the emitted tokens may not, because every draft is verified by the main
model before a single one is written.

Runs against the tiny random-init fixture the oracle job already builds
(tools/make_dsv41_tiny.py): no checkpoint, no fast disk.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_serve_harness import PrefixReuseContract, PromptCancelContract, ServeEngine  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / ("deepseek_v41.exe" if sys.platform == "win32" else "deepseek_v41")
FIXTURE = Path(os.environ.get("DSV41_TINY", HERE / "dsv41_tiny"))


@unittest.skipUnless(ENGINE.exists() and (FIXTURE / "model.safetensors").exists(),
                     "built V4.1 engine and tiny fixture required")
class Dsv41ContextTest(unittest.TestCase):
    def setUp(self):
        self.engine = ServeEngine(ENGINE, ["8"],
            {"SNAP": str(FIXTURE), "SERVE": "1", "CTX": "32",
             "OMP_NUM_THREADS": "2", "V41_DSPARK": "0"}, reuse=False)
        self.addCleanup(self.engine.p.stdout.close)
        self.addCleanup(self.engine.p.stderr.close)
        self.addCleanup(self.engine.close)

    def request(self, size, budget, logprobs=0):
        prompt = b"a" * size  # the fixture's tokenizer has one id per byte
        header = f"SUBMIT ctx 0 {size} {budget} 0 1 logprobs={logprobs}\n".encode()
        self.engine.p.stdin.write(header + prompt + b"\n")
        self.engine.p.stdin.flush()
        frames = []
        while True:
            line = self.engine.p.stdout.readline()
            self.assertTrue(line, "engine closed before completing the request")
            fields = line.decode().split()
            if fields[0] in ("DATA", "ECHO"):
                self.engine.p.stdout.read(int(fields[2]))
                self.engine.p.stdout.readline()
            frames.append(fields)
            if fields[0] in ("DONE", "ERROR"):
                return frames

    def test_output_ceiling_leaves_one_token(self):
        frames = self.request(31, 5000)
        self.assertEqual(frames[-1][:4], ["DONE", "ctx", "STAT", "1"])
        self.assertIn(["ACCEPT", "ctx", "31"], frames)

    def test_full_context_is_valid_only_for_scoring(self):
        frames = self.request(32, 0, logprobs=1)
        self.assertEqual(frames[-1][:4], ["DONE", "ctx", "STAT", "0"])
        self.assertEqual(sum(f[0] == "ECHO" for f in frames), 31)
        self.assertFalse(any(f[0] == "DATA" for f in frames))
        frames = self.request(32, 1)
        self.assertEqual(frames[-1][:3], ["ERROR", "ctx", "CONTEXT_EXCEEDED"])

    def test_oversized_scoring_prompt_is_not_truncated(self):
        frames = self.request(33, 0, logprobs=1)
        self.assertEqual(frames[-1][:3], ["ERROR", "ctx", "CONTEXT_EXCEEDED"])
        self.assertFalse(any(f[0] in ("ACCEPT", "ECHO", "DATA") for f in frames))
        # Refusal drains the request and leaves the next one usable.
        self.assertEqual(self.request(4, 1)[-1][:4], ["DONE", "ctx", "STAT", "1"])


@unittest.skipUnless(ENGINE.exists() and (FIXTURE / "model.safetensors").exists(),
                     "built V4.1 engine and tiny fixture required")
class Dsv41RefusedImageTest(unittest.TestCase):
    """A refused IMAGE is an ERROR for its request, whose SUBMIT is already on the wire: it is
    dropped, not answered as if it had no picture (#3471)."""
    CONTAINER_TOKENS = 1024   # max_image_tokens of the released config.json

    def spawn(self, slots):
        engine = ServeEngine(ENGINE, ["8"],
            {"SNAP": str(FIXTURE), "SERVE": "1", "CTX": "32", "KV_SLOTS": str(slots),
             "OMP_NUM_THREADS": "2", "V41_DSPARK": "0"}, reuse=False)
        self.addCleanup(engine.p.stdout.close)
        self.addCleanup(engine.p.stderr.close)
        self.addCleanup(engine.close)
        return engine

    def refused(self, engine, rid, size, rows, cols):
        """The ERROR of the IMAGE `rid`; the frame after it belongs to the next request."""
        engine.p.stdin.write(f"IMAGE {rid} {size} {rows} {cols}\n".encode())
        for left in range(size, 0, -(1 << 20)):
            engine.p.stdin.write(bytes(min(left, 1 << 20)))
        engine.p.stdin.write(b"\n" + f"SUBMIT {rid} 0 4 1 0 1\n".encode() + b"aaaa\n")
        engine.p.stdin.write(b"SUBMIT next 0 4 1 0 1\naaaa\n")
        engine.p.stdin.flush()
        frames = []   # what the engine says about `rid`
        while True:
            line = engine.p.stdout.readline().decode("latin-1")
            self.assertTrue(line, "engine closed before completing the request")
            fields = line.split()
            if fields[0] == "DATA":
                engine.p.stdout.read(int(fields[2]) + 1)
            if fields[1:2] == [rid]:
                frames.append(line)
            if fields[0] in ("DONE", "ERROR") and fields[1] == "next":
                break
        self.assertEqual([f.split()[0] for f in frames], ["ERROR"], frames)
        self.assertEqual(fields[0], "DONE", line)   # the next request has its answer
        return frames[0]

    def test_an_image_over_the_cap_is_an_error(self):
        for slots in (1, 2):
            with self.subTest(slots=slots):
                said = self.refused(self.spawn(slots), "big", (64 << 20) + 4, 1, 1)
                self.assertIn("over 64 MiB", said)

    def test_the_largest_image_of_the_container_is_read(self):
        # 9 patches of 14 x 14 x 3 floats a token. The grid is wrong on purpose: that it is
        # what the engine objects to says that the frame was read, not refused for its size.
        size = self.CONTAINER_TOKENS * 9 * 14 * 14 * 3 * 4
        for slots in (1, 2):
            with self.subTest(slots=slots):
                self.assertIn("does not match its grid", self.refused(self.spawn(slots), "photo", size, 1, 1))


@unittest.skipUnless(ENGINE.exists(), "deepseek_v41 is not built")
@unittest.skipUnless((FIXTURE / "model.safetensors").exists(),
                     "tiny dsv41 fixture is absent (tools/make_dsv41_tiny.py)")
class Dsv41PrefixServeTest(PrefixReuseContract, PromptCancelContract, unittest.TestCase):
    # a cancelled prompt's rows are in the window rings and the compressor's groups: the
    # engine starts over (model_reset, 0 tokens held), and the next turn reads its prompt whole
    PROMPT_CANCEL_KEEPS_PREFIX = False

    # a short request between two turns parks the conversation (park.h)
    PARKS = True
    PARK_DECIDES_NEXT = True

    # This fixture's vocabulary is the byte range, so a reply survives the round
    # trip and the replay scenario can require reuse to fire. It is also the
    # scenario that covers the speculative rollback: DSpark drafts through that
    # turn, the main model rejects some of them, and the record has to give those
    # positions back or the next turn finds a prefix the caches no longer hold.
    REPLAY_REUSES = True

    SNAP = None   # the fixture; a subclass names another copy

    def spawn(self, log_prefix=True, reuse=True):
        # Reuse is opt-in on this engine (see the comment on kv_prefix_on), so
        # the arm that wants it has to ask. `reuse=False` still wins: the harness
        # sets COLI_KV_PREFIX=0 after this env is merged.
        return ServeEngine(ENGINE, ["8"],
                           {"SNAP": str(self.SNAP or FIXTURE), "SERVE": "1", "COLI_KV_PREFIX": "1"},
                           log_prefix=log_prefix, reuse=reuse)

    def test_a_turn_that_replays_the_reply_is_never_wrong(self):
        """Overridden, because on this engine it is not true, and the reason is
        the architecture rather than the wiring.

        A query reads one set of index keys when its position is PREFILLED (its
        layer's own index owner, masked to the query's reach) and another when
        the position is DECODED (whatever was published last). Both are the
        vendor's: give the prefill the decode schedule and the tiny oracle drops
        to 7/8, give the decode the prefill owner and it drops to 1/8. So a
        position generated in an earlier turn does not attend the way the same
        text attends when prefilled cold, and a prefix that contains the reply
        cannot reproduce a cold engine's answer.

        What this asserts instead is what does hold, and what a user is entitled
        to: the reuse fires, the engine is deterministic about it, and turning
        reuse off returns the cold answer exactly. The exactness of a resumed
        PREFILL -- the part that is ours to get right -- is gated by
        test_a_resumed_prefill_matches_a_cold_one below.
        """
        opening = b"The capital of France is"

        warm = self.spawn()
        reply = warm.ask("1", opening, max_tok=8)
        second = opening + reply + b" and the capital of Spain is"
        got = warm.ask("2", second, max_tok=8)
        log = warm.close()

        again = self.spawn(log_prefix=False)
        again.ask("1", opening, max_tok=8)
        twice = again.ask("2", second, max_tok=8)
        again.close()

        off = self.spawn(log_prefix=False, reuse=False)
        off.ask("1", opening, max_tok=8)
        without = off.ask("2", second, max_tok=8)
        off.close()

        cold = self.spawn(log_prefix=False, reuse=False)
        fresh = cold.ask("1", second, max_tok=8)
        cold.close()

        self.assertIn("[PREFIX] reusing", log,
                      "the turn that replays the reply did not reuse: the record "
                      "does not describe the generated positions.\n"
                      "engine said:\n" + (log or "(nothing on stderr)"))
        self.assertEqual(got, twice, "the reused answer is not deterministic")
        self.assertEqual(without, fresh,
                         "with reuse off, the second turn must still be a cold prefill")

    def test_a_resumed_prefill_matches_a_cold_one(self):
        """The exactness that IS ours: a prefill that resumes mid-sequence has to
        compute what a cold prefill computes for the same positions.

        This is what the index-key schedule fix is for. It used to select the
        speculative batch by `start_pos > 0`, which a resumed prefill also
        matches, so its rows read another layer's published keys and picked a
        different index top-k. Every turn here asks for one token, so nothing
        generated enters the record and the whole prefix is prefilled text.
        """
        full = b"The capital of France is a question about geography and the capital of Spain is another one"
        cold = self.spawn(log_prefix=False)
        expected = cold.ask("1", full, max_tok=8)
        cold.close()

        for tail in (4, 12, 24, 48):
            with self.subTest(tail=tail):
                warm = self.spawn()
                warm.ask("1", full[:-tail])
                got = warm.ask("2", full, max_tok=8)
                log = warm.close()
                self.assertIn("[PREFIX] reusing", log, "no reuse, so nothing is proven")
                self.assertEqual(got, expected,
                                 f"a prefill resumed {tail} bytes from the end does not "
                                 f"reproduce the cold one")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(ENGINE.exists() and (FIXTURE / "model.safetensors").exists(),
                     "built V4.1 engine and tiny fixture required")
class Dsv41WideWindowParkTest(Dsv41PrefixServeTest):
    """The contract again with the window wider than the rows a short request keeps apart
    (#2703): a second short request beside a parked conversation starts over on those rows
    alone, the conversation's window rows past them stay where they are."""

    @classmethod
    def setUpClass(cls):
        root = Path(tempfile.mkdtemp(prefix="dsv41-wide-"))
        cls.addClassCleanup(shutil.rmtree, root, True)
        cls.SNAP = root / "fixture"
        shutil.copytree(FIXTURE, cls.SNAP)
        config = json.loads((cls.SNAP / "config.json").read_text())
        config["window_size"] = config["sliding_window"] = 64
        (cls.SNAP / "config.json").write_text(json.dumps(config))
