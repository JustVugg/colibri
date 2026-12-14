"""The prefix store on Amazon Ergo (prefix_store.h, ergo.c's ergo_ps_*): prompts read are kept by content,
and a later request that starts with one reads only what follows, with the logits a fresh read gives.

Three of Ergo's four layers attend a sliding window kept as a ring, which cannot be wound back, so a
conversation resumes from a checkpoint where a turn ends (<ctrl100>) or from the end of what the slot
held. Ergo's store keeps blocks of 32 tokens by default (a prompt token costs it a third of a second);
here 16. Each scenario against a fresh engine answering the same request alone, every step's top five
logits:

- a new conversation on the first one's system turn takes the checkpoint where that turn ends;
- the first conversation back after another one on ANOTHER system turn took the slot: its turn-end
  checkpoint;
- a budget too small for anything, COLI_PREFIX_STORE=0 and COLI_KV_PREFIX=0 keep and take nothing.

The fixture is tools/make_ergo_tiny.py's (its window 8 tokens: every prompt outgrows it); the test gives
it a byte tokenizer whose id 300 is <ctrl100>, the token that ends a turn, 301 <ctrl0>, and a text to
every other id past the bytes, so any reply comes back as the same ids.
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
ENGINE = HERE / ("ergo.exe" if sys.platform == "win32" else "ergo")
FIXTURE = Path(os.environ.get("ERGO_TINY", HERE / "ergo_tiny"))

END, OPEN = b"<ctrl100>", b"<ctrl0>"
SYSTEM = b"(12+34=46; 7*8=56; 9-3=6; 5*5=25; 3+3=6; 12+34=46;)"
OTHER = b"(40-8=32; 6*6=36; 2+9=11; 8/4=2; 1+1=2; 40-8=32;)"
Q1, Q2, Q3 = b" 1+1=2; 2+2=4; 3+3=", b" 9*9=81; 8*8=64; 7*7=", b" 5-1=4; 6-1=5; 7-1="


def system_turn(system=SYSTEM):
    return b"System" + OPEN + system + END


def chat(*turns, system=SYSTEM):
    """A prompt in Ergo's format: the system turn, each user turn, then the reply's opening."""
    out = system_turn(system)
    for text in turns:
        out += b"\nUser" + OPEN + text + END
    return out + b"\nAssistant" + OPEN


def ntok(prompt):
    """The prompt's tokens: a byte each, an added token (<ctrlN>, <xN>) one."""
    return len(re.sub(rb"<(?:ctrl|x)[0-9]+>", b"#", prompt))


def logits(log, k=None):
    """Every step's [LOGITS] line, or request k's (0-based): a request starts where the engine says
    what it reuses."""
    reqs, cur = [], None
    for line in log.splitlines():
        if line.startswith("[PREFIX] reusing") or line.startswith("[PREFIX] no reuse"):
            cur = []
            reqs.append(cur)
        elif line.startswith("[LOGITS]") and cur is not None:
            cur.append(line)
    if k is None:
        return [line for r in reqs for line in r]
    return reqs[k] if k < len(reqs) else []


@unittest.skipUnless(ENGINE.exists(), "ergo is not built")
@unittest.skipUnless((FIXTURE / "model.safetensors.index.json").exists(),
                     "tiny Ergo fixture is absent (make ergo-tiny-generate)")
class ErgoPrefixStoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="ergops_"))
        for f in FIXTURE.iterdir():
            if f.name != "tokenizer.json" and not f.name.startswith(".coli_"):
                os.symlink(f.resolve(), cls.dir / f.name)
        vocab = byte_level_vocab(256)
        added = []
        for tid in range(256, 320):
            text = "<ctrl100>" if tid == 300 else "<ctrl0>" if tid == 301 else f"<x{tid}>"
            vocab[text] = tid
            added.append({"id": tid, "content": text, "special": tid in (300, 301)})
        (cls.dir / "tokenizer.json").write_text(json.dumps({
            "version": "1.0", "added_tokens": added,
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
        }), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def spawn(self, **env):
        base = {"SNAP": str(self.dir), "SERVE": "1", "OMP_NUM_THREADS": "2", "USAGE_SAVE": "0",
                "COLI_VULKAN": "0", "COLI_CUDA": "0", "ERGO_DENSE_BITS": "32",
                "COLI_PREFIX_STORE_BLOCK": "16", "COLI_PARK_MIN": "16", "COLI_LOGIT_DUMP": "1"}
        base.update(env)
        e = ServeEngine(ENGINE, ["8"], base, log_prefix=True)
        timer = threading.Timer(120, e.p.kill)
        timer.daemon = True
        timer.start()
        self.addCleanup(timer.cancel)
        self.addCleanup(e.close)
        return e

    def fresh(self, prompt, max_tok, **env):
        """A fresh engine's bytes and every step's top logits for this request alone, the store off."""
        if "COLI_PREFIX_STORE" not in env:
            env = dict(env, COLI_PREFIX_STORE="0")
        e = self.spawn(**env)
        out = e.ask("fresh", prompt, max_tok=max_tok)
        return out, logits(e.close(), 0)

    def same(self, log, k, prompt, out, max_tok=6, **env):
        """Request k (0-based) of a session gave the bytes and the logits a fresh read of it does."""
        f_out, f_lo = self.fresh(prompt, max_tok, **env)
        self.assertEqual(out, f_out, "bytes differ from a fresh read")
        lo = logits(log, k)
        self.assertTrue(lo, "no logits for the request")
        self.assertEqual(lo, f_lo, "logits differ from a fresh read")

    def hits(self, log):
        return [(int(a), int(b)) for a, b in re.findall(r"\[PREFIX\] (\d+) of (\d+) prompt tokens from the store", log)]

    def test_new_conversation_on_the_same_system_turn(self):
        e = self.spawn()
        a = e.ask("a1", chat(Q1), max_tok=6)
        b = e.ask("b1", chat(Q2), max_tok=6)
        log = e.close()
        self.assertEqual([h[0] for h in self.hits(log)], [ntok(system_turn())], log[-3000:])
        self.same(log, 0, chat(Q1), a)
        self.same(log, 1, chat(Q2), b)

    def test_back_after_another_system_turn(self):
        e = self.spawn()
        p1 = chat(Q1)
        a = e.ask("a1", p1, max_tok=6)
        e.ask("o1", chat(Q2, system=OTHER), max_tok=6)    # another system turn: the rows are its own now
        p2 = p1 + a + END + b"\nUser" + OPEN + Q3 + END + b"\nAssistant" + OPEN
        a2 = e.ask("a2", p2, max_tok=6)
        log = e.close()
        self.assertTrue(self.hits(log), log[-3000:])
        self.assertGreaterEqual(self.hits(log)[-1][0], ntok(p1 + a) - 1, log[-3000:])   # the first turn as it ended
        self.same(log, 2, p2, a2)

    def test_nothing_kept_or_taken(self):
        for env in ({"COLI_PREFIX_STORE_MB": "0"}, {"COLI_PREFIX_STORE": "0"}, {"COLI_KV_PREFIX": "0"}):
            with self.subTest(**env):
                e = self.spawn(**env)
                e.ask("a1", chat(Q1), max_tok=6)
                b = e.ask("b1", chat(Q2), max_tok=6)
                log = e.close()
                self.assertNotIn("from the store", log)
                self.same(log, 1, chat(Q2), b, **env)


if __name__ == "__main__":
    unittest.main()
