"""qwen36's int4 experts on the CPU when the layer's cache lacks some of a step's: a prompt reads
each of them once, a token its missing ones together, and the logits are those of a cache that
holds them all.

In token order (Q36_EXPERT_JOBS=0) a prompt that routes to more experts than the cache has room for
evicts them and reads them again for as long as it runs. The fixture is test_qwen36_graph's int4
one: 8 layers of 64 experts, 4 a token.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_qwen36_graph import EXPERTS, LAYERS, TOPK, VOCAB, write_fixture

HERE = Path(__file__).resolve().parent.parent
ENGINE = Path(os.environ.get("QWEN36_ENGINE", HERE / ("qwen36.exe" if sys.platform == "win32" else "qwen36")))
TOKENS = 256    # one step of the teacher-forced pass (Q36_TF_ROWS)
PROMPT = 40     # of them, the prompt of the runs that then write a token at a time
CACHE = re.compile(r"hit=(\d+) miss=(\d+)")


@unittest.skipUnless(ENGINE.exists(), "build qwen36 first")
class QwenPromptJobsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.snap = cls.tmp.name
        write_fixture(cls.snap)
        ids = [(i * i * 7 + i * 13 + 5) % (VOCAB - 3) for i in range(TOKENS)]
        cls.ref = os.path.join(cls.snap, "ref.json")
        Path(cls.ref).write_bytes(json.dumps({"prompt_ids": ids[:PROMPT], "full_ids": ids}).encode())
        cls.all_logits, cls.all_hits, cls.all_misses = cls.run_engine(EXPERTS)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_engine(cls, cap, answer=False, **extra):
        """(logits, cache hits, cache misses): every position of a prompt of TOKENS in one step, or
        with answer=True every token written after a prompt of PROMPT."""
        dump = os.path.join(cls.snap, "logits.bin")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("COLI_", "Q36_", "QWEN", "PAR_LOAD", "PF_", "PILOT"))}
        env.update({"SNAP": cls.snap, "DUMP": dump, "OMP_NUM_THREADS": "4"}, **extra)
        if not answer:
            env["TF"] = "1"
        p = subprocess.run([str(ENGINE), str(cap), "4", cls.ref], env=env, capture_output=True, text=True, timeout=300)
        log = p.stdout + p.stderr
        counts = CACHE.search(log)
        if not counts:
            raise AssertionError(f"cap {cap}: rc {p.returncode}\n{log[-3000:]}")
        if "expert kernel: planar int4" not in log:
            raise AssertionError("the fixture did not run through the shared int4 kernel:\n" + log[-1500:])
        if "unknown variable Q36_EXPERT_JOBS" in log:
            raise AssertionError("coli_env.h does not list Q36_EXPERT_JOBS")
        return Path(dump).read_bytes(), int(counts[1]), int(counts[2])

    def test_a_full_cache_counts_every_pair(self):
        self.assertEqual(len(self.all_logits), TOKENS * VOCAB * 4)
        self.assertEqual(self.all_hits + self.all_misses, TOKENS * TOPK * LAYERS)
        self.assertGreater(self.all_misses, LAYERS * EXPERTS // 2, "the prompt routes to too few experts to test with")
        self.assertEqual(self.run_engine(EXPERTS, Q36_EXPERT_JOBS="0"), (self.all_logits, self.all_hits, self.all_misses))

    def test_a_short_cache_reads_each_expert_once(self):
        for cap in (1, 2, TOPK, 7, 16, 48, EXPERTS - 1):
            for reads in ({}, {"PF_CHUNK": "1"}, {"PAR_LOAD": "0"}) if cap in (2, 16) else ({},):
                with self.subTest(cap=cap, **reads):
                    logits, hits, misses = self.run_engine(cap, **reads)
                    self.assertEqual(misses, self.all_misses, "an expert was read twice")
                    self.assertEqual(hits, self.all_hits)
                    self.assertEqual(logits, self.all_logits, "the logits moved with the cache's size")

    def test_float_activations_too(self):
        want = self.run_engine(EXPERTS, QWEN_EXPERT_ACT="f32")
        self.assertNotEqual(want[0], self.all_logits, "QWEN_EXPERT_ACT=f32 changed nothing: the test compares one mode with itself")
        self.assertEqual(self.run_engine(9, QWEN_EXPERT_ACT="f32"), want)

    def test_token_order_reads_them_again(self):
        """The switch, and what the order saves: the same logits for many more reads."""
        logits, _, misses = self.run_engine(16, Q36_EXPERT_JOBS="0")
        self.assertEqual(logits, self.all_logits)
        self.assertGreater(misses, 4 * self.all_misses)

    def test_an_answer_is_the_full_cache_s(self):
        want, _, _ = self.run_engine(EXPERTS, answer=True, Q36_EXPERT_JOBS="0")
        self.assertEqual(len(want), (TOKENS - PROMPT) * VOCAB * 4)
        alone = {"COLI_LOOKUP": "0"}   # one row a step: without it a step verifies drafts too, more or fewer with its speed
        # HOT: two experts a layer pinned after the prompt, fewer slots left than a token needs
        more = [{**extra, **alone} for extra in ({"PAR_LOAD": "0"}, {"HOT": "2"}, {"PILOT": "1", "WIDE": "2"}, {"Q36_EXPERT_JOBS": "0"})]
        for cap in (1, 3, TOPK, 20):
            for extra in ({}, alone, *(more if cap in (3, 20) else ())):
                with self.subTest(cap=cap, **extra):
                    logits, hits, misses = self.run_engine(cap, answer=True, **extra)
                    self.assertEqual(logits, want, "the logits moved with the cache's size")
                    if extra:
                        self.assertEqual(hits + misses, (TOKENS - 1) * TOPK * LAYERS)


if __name__ == "__main__":
    unittest.main()
