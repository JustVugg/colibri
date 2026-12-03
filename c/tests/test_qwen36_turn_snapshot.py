"""Qwen3.6's turn snapshot (qwen36.c's q36_tts_*), against the tiny fixture.

Qwen3.6's chat template drops a past reply's <think> block once the next user message comes. The
engine's state holds the reply as it was generated, think block included, so the next user turn
leaves it right after the reply's `<|im_start|>assistant\\n`; the DeltaNet layers cannot step back
and the prompt-end snapshots of the turn's tool rounds all lie past that point, so every user turn
read the whole conversation again. The engine now keeps the state where a user turn's reply opens
(the prompt's last <|im_start|>) and the next user turn resumes from it.

Each scenario runs an agent-shaped session (a user turn, a tool round, the next user turn whose
prompt drops the first reply's think block) and checks that the next turn resumes from the turn
snapshot and gives the bytes and every logit a fresh engine gives the same prompt with the
snapshot off (one read from position 0; on the CPU a prompt's sums do not depend on where it is
cut). The prefix store is off in both, so the turn snapshot alone carries the reuse.

The fixture's byte tokenizer gains the special token that opens a message (<|im_start|>, id 300 of
the fixture's 320). QWEN36_TS_ENV="K=V,..." adds settings to every engine (an MTP fixture:
QWEN36_TINY=<its dir> QWEN36_TS_ENV=Q36_MTP=1).
"""
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_serve_harness import ServeEngine, byte_level_vocab  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / ("qwen36.exe" if sys.platform == "win32" else "qwen36")
FIXTURE = Path(os.environ.get("QWEN36_TINY", HERE / "qwen36_tiny_c"))
EXTRA = dict(kv.split("=", 1) for kv in os.environ.get("QWEN36_TS_ENV", "").split(",") if "=" in kv)

OPEN, END = b"<|im_start|>", b"<|im_end|>\n"
SYSTEM = OPEN + b"system\nYou are a careful agent. Read every file before you edit it." + END
U1, U2 = b"List the files and read README.md.", b"Now write geo.py with haversine_km."
TOOL = OPEN + b"user\n<tool_response>\nREADME.md cities.csv\n</tool_response>" + END


def ntok(b):
    """Prompt ids of these bytes: one per byte, one per added token (<|im_start|>, a reply's <|tNNN|>)."""
    return len(re.findall(rb"<\|im_start\|>|<\|t\d+\|>|.", b, re.S))


def logits(log):
    return [l for l in log.splitlines() if l.startswith("[LOGITS]")]


@unittest.skipUnless(ENGINE.exists(), "qwen36 is not built")
@unittest.skipUnless((FIXTURE / "model-globals.safetensors").exists(),
                     "tiny qwen36 container is absent (tools/convert_qwen36.py)")
class Qwen36TurnSnapshotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="q36ts_"))
        for f in FIXTURE.iterdir():
            if f.is_file() and f.name != "tokenizer.json":
                shutil.copy2(f, cls.dir / f.name)
        vocab, added = byte_level_vocab(256), []
        for tid in range(256, 320):
            text = "<|im_start|>" if tid == 300 else f"<|t{tid}|>"
            vocab[text] = tid
            added.append({"id": tid, "content": text, "special": tid == 300})
        (cls.dir / "tokenizer.json").write_text(json.dumps({
            "version": "1.0", "added_tokens": added,
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
        }), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def spawn(self, **env):
        base = {"SNAP": str(self.dir), "SERVE": "1", "COLI_DENSE_I8": "0", "KV_SLOTS": "1",
                "COLI_VULKAN": "0", "COLI_VK_CHAIN": "0", "COLI_CUDA": "0", "COLI_CUDA_CHAIN": "0",
                "COLI_PREFIX_STORE": "0", "COLI_PARK": "0", "Q36_MAXT": "2048", "COLI_LOGIT_DUMP": "1"}
        base.update(EXTRA)
        base.update(env)
        e = ServeEngine(ENGINE, ["8", "8"], base, log_prefix=True)
        timer = threading.Timer(180, e.p.kill)
        timer.daemon = True
        timer.start()
        self.addCleanup(timer.cancel)
        self.addCleanup(e.close)
        return e

    def session(self, e, n=6):
        """User turn 1, its tool round, then user turn 2 with turn 1's think blocks dropped."""
        p1 = SYSTEM + OPEN + b"user\n" + U1 + END + OPEN + b"assistant\n<think>\n"
        r1 = e.ask("t1", p1, max_tok=n)
        # the tool round resends the reply as generated (think block kept: after the last query)
        p2 = p1 + r1 + END + TOOL + OPEN + b"assistant\n<think>\n"
        r2 = e.ask("t1r2", p2, max_tok=n)
        # the next user turn: both replies of turn 1 without their think blocks
        p3 = (SYSTEM + OPEN + b"user\n" + U1 + END + OPEN + b"assistant\nI will list them." + END + TOOL +
              OPEN + b"assistant\nREADME.md and cities.csv." + END + OPEN + b"user\n" + U2 + END +
              OPEN + b"assistant\n<think>\n")
        r3 = e.ask("t2", p3, max_tok=n)
        return (p1, p2, p3), (r1, r2, r3)

    def fresh(self, prompt, n=6):
        e = self.spawn(COLI_TURN_SNAPSHOT="0", COLI_PROMPT_SNAPSHOT="0")
        out = e.ask("fresh", prompt, max_tok=n)
        return out, logits(e.close())

    def test_next_user_turn_resumes_from_the_turn_snapshot(self):
        e = self.spawn()
        (p1, p2, p3), (_, _, r3) = self.session(e)
        log = e.close()
        cut = ntok(p1) - ntok(OPEN + b"assistant\n<think>\n")   # where turn 1's reply opens
        self.assertIn(f"[PREFIX] turn snapshot at {cut} tokens", log, log[-3000:])
        # the tool round reused the held state and kept the snapshot of the turn
        self.assertRegex(log, rf"\[PREFIX\] reusing \d+ of {ntok(p2)} prompt tokens")
        self.assertEqual(log.count("[PREFIX] turn snapshot at"), 2, log[-3000:])   # turn 1 and turn 2, not the tool round
        self.assertIn(f"[PREFIX] resuming from the turn snapshot: {cut} of {ntok(p3)} prompt tokens", log, log[-3000:])
        f_out, f_lo = self.fresh(p3)
        self.assertEqual(r3, f_out, "the resumed turn answered otherwise than a fresh read")
        self.assertEqual(logits(log)[2 * 6:3 * 6], f_lo, "logits differ from a fresh read")

    def test_off_reads_the_conversation_again(self):
        e = self.spawn(COLI_TURN_SNAPSHOT="0")
        (_, _, p3), (_, _, r3) = self.session(e)
        log = e.close()
        self.assertNotIn("turn snapshot", log, log[-3000:])
        self.assertIn(f"[PREFIX] no reuse: held=", log)
        self.assertIn(f"prompt={ntok(p3)}", log, log[-3000:])
        self.assertEqual(r3, self.fresh(p3)[0])

    def test_a_read_cancelled_after_the_turn_snapshot_goes_back_to_it(self):
        """The next user turn resumes from the turn snapshot and its client goes away mid-read: the
        prompt-end snapshot (the tool round's) lies past where the read began, so only the turn
        snapshot is the state again; the same turn sent once more resumes from it, not from 0."""
        # the CANCEL held back one check: the read stops after the first layer, a DeltaNet one
        e = self.spawn(COLI_PROMPT_BREAK_AFTER="1")
        p1 = SYSTEM + OPEN + b"user\n" + U1 + END + OPEN + b"assistant\n<think>\n"
        r1 = e.ask("t1", p1, max_tok=6)
        p2 = p1 + r1 + END + TOOL + OPEN + b"assistant\n<think>\n"
        e.ask("t1r2", p2, max_tok=6)
        p3 = (SYSTEM + OPEN + b"user\n" + U1 + END + OPEN + b"assistant\nI will list them." + END + TOOL +
              OPEN + b"assistant\nREADME.md and cities.csv." + END + OPEN + b"user\n" + U2 + END +
              OPEN + b"assistant\n<think>\n")
        frame, written = e.ask_cancelled("t2c", p3)
        r3 = e.ask("t2", p3, max_tok=6)
        log = e.close()
        cut = ntok(p1) - ntok(OPEN + b"assistant\n<think>\n")
        self.assertEqual(frame, "ERROR t2c CANCELLED", log[-3000:])
        self.assertEqual(written, b"")
        self.assertIn("[PREFIX] cancelled while reading the prompt", log, log[-3000:])
        self.assertIn(f"back to the turn snapshot, {cut} tokens", log, log[-3000:])
        self.assertIn(f"cancelled while reading the prompt: {cut} of {ntok(p3)} prompt tokens held", log,
                      log[-3000:])
        tail = log.split("cancelled while reading the prompt", 1)[1]
        # the state is the snapshot's again: the record reuses it as it stands
        self.assertIn(f"[PREFIX] reusing {cut} of {ntok(p3)} prompt tokens", tail, tail[-3000:])
        f_out, f_lo = self.fresh(p3)
        self.assertEqual(r3, f_out, "the turn after the cancel answered otherwise than a fresh read")
        self.assertEqual(logits(log)[2 * 6:3 * 6], f_lo, "logits differ from a fresh read")


if __name__ == "__main__":
    unittest.main()
