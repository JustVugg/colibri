"""What Mistral 5 Flash's release has that Nano's does not, on a random model in the engine's container:

- 32 attention heads (the card's kernels take 16 a launch);
- the router's bias on the logits, not on the sigmoid scores (params.json, moe.router_bias_space "logit");
- the GDP's log decay held above a bound (gdp.decay.lower_bound).

The last two are checked on the CPU against a model where the plain engine must give the same: with no biases the space
does not matter, biases that outweigh every score pick the same experts in either, and a bound of nearly 0 is a decay
rate of nearly 0. The card (NC_TEST_CUDA=1, its 4-bit products in float as the CPU's: NC_Q8=0) or an Apple GPU
(NC_TEST_METAL=1) then gives the CPU's top logits, the prompt in chunks and a token at a time.
"""
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_nemochonk_prefix_store as nano  # noqa: E402

IDS = ",".join(str(1 + (i * 37) % 300) for i in range(60))   # past the indexer's 24 keys


@unittest.skipUnless(nano.ENGINE.exists(), "nemochonk is not built")
class NemochonkFlash(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="nemochonkflash_")
        cls.models = {}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def model(self, **ranges):
        """The random model with 32 heads, the tensors whose name ends in a key of ranges drawn from its range instead."""
        key = json.dumps(ranges)
        if key not in self.models:
            d = Path(self.tmp.name) / str(len(self.models))
            d.mkdir()
            f32 = nano.Container.f32

            def drawn(c, name, shape, lo, hi):
                f32(c, name, shape, *ranges.get(name.rsplit(".", 1)[-1], (lo, hi)))
            with mock.patch.object(nano, "NH", 32), mock.patch.object(nano.Container, "f32", drawn):
                nano.write_model(d, seed=5)
            self.models[key] = d
        return self.models[key]

    def run_engine(self, space=None, bound=None, gpu=False, check=True, ranges={}, **env):
        d = self.model(**ranges)
        p = json.loads((d / "params.json").read_text(encoding="utf-8"))
        p["moe"].pop("router_bias_space", None)
        p["gdp"].pop("decay", None)
        if space:
            p["moe"]["router_bias_space"] = space
        if bound is not None:
            p["gdp"]["decay"] = {"lower_bound": bound}
        (d / "params.json").write_text(json.dumps(p), encoding="utf-8")
        return subprocess.run([str(nano.ENGINE), "--model", str(d), "--ids", IDS, "-n", "6", "--top", "5"]
                              + (["--cuda", "--cache-gb", "0.25"] if gpu else []),
                              env=dict(os.environ, OMP_NUM_THREADS="2", NC_NO_USAGE_SAVE="1", **env),
                              capture_output=True, text=True, errors="replace", check=check, timeout=300)

    def top(self, *a, **k):
        """[[(id, logit)] a step]"""
        r = self.run_engine(*a, **k)
        rows = [re.findall(r" \((\d+) .*? (-?\d+\.\d{3})\)", line) for line in r.stdout.splitlines() if "] top:" in line]
        self.assertTrue(rows and all(rows), r.stdout + r.stderr)
        return [[(int(i), float(v)) for i, v in row] for row in rows]

    def test_defaults_are_nanos(self):
        self.assertEqual(self.top(), self.top(space="score"))
        self.assertEqual(self.top(), self.top(bound=-1e30))

    def test_the_routers_bias_space(self):
        self.assertNotEqual(self.top(), self.top(space="logit"))
        for lo, hi in ((0, 0), (-1e6, 1e6)):
            r = {"router_biases": (lo, hi)}
            self.assertEqual(self.top(ranges=r), self.top(space="logit", ranges=r), (lo, hi))

    def test_the_decays_bound(self):
        self.assertNotEqual(self.top(), self.top(bound=-1e-3))
        self.assertEqual(self.top(bound=-1e-30), self.top(ranges={"A_log": (-90, -90)}))

    def test_an_unknown_space_is_refused(self):
        r = self.run_engine(space="cosine", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("router_bias_space cosine", r.stderr)

    @unittest.skipUnless(nano.GPU, "NC_TEST_CUDA=1 or NC_TEST_METAL=1")
    def test_the_card_gives_the_cpus_logits(self):
        want = self.top("logit", -1e-3)
        for name, env in (("chunks", {}), ("a token at a time", {"NC_PREFILL": "0"})):
            with self.subTest(name):
                got = self.top("logit", -1e-3, gpu=True, NC_Q8="0", **env)
                self.assertEqual([r[0][0] for r in got], [r[0][0] for r in want])
                for g, w in zip(got, want):
                    self.assertAlmostEqual(g[0][1], w[0][1], delta=0.01)


if __name__ == "__main__":
    unittest.main()
