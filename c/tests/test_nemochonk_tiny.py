"""The float32 Torch reference of tools/make_nemochonk_tiny.py (Mistral 5 Nano, GGUF arch
"nemochonk"), on its tiny random-weight model.

  - the tiny layer pattern has both mixers (gated DeltaProduct, sparse MQA) and every FFN kind
    (dense, latent MoE, none), with at least one attention + MoE block;
  - forward gives [tokens, vocab] finite logits and is causal (a prefix gives the prefix's rows);
  - the incremental Decoder (GDP state, conv ring, KV and indexer cache) gives forward's logits
    token by token;
  - the indexer's top-k selection changes the logits once there are more keys than index_topk;
  - one GDP update with a single Householder step, no decay and beta 1 is the delta rule
    S <- S - beta * (S k - v) k^T, checked on a hand-computed 2x2 state.

Skipped when torch is missing.
  python3 -m unittest -v tests.test_nemochonk_tiny"""
import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:   # pragma: no cover
    torch = None

if torch is not None:   # the generator exits without torch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import make_nemochonk_tiny as nc

IDS = [1, 17, 99, 5, 64, 3, 127, 42, 8, 77, 23, 110]


@unittest.skipIf(torch is None, "torch is not installed")
class NemochonkTinyReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = nc.tiny_config()
        cls.w = nc.random_weights(cls.c, seed=0)

    def test_tiny_pattern_covers_all_kinds(self):
        blocks = nc.layer_blocks(self.c)
        self.assertEqual(len(blocks), 8)
        self.assertEqual({m for m, _ in blocks}, {"gdp", "attn"})
        self.assertEqual({f for _, f in blocks}, {"dense", "moe", "none"})
        self.assertIn(("attn", "moe"), blocks)

    def test_shapes(self):
        logits = nc.forward(self.c, self.w, IDS)
        self.assertEqual(tuple(logits.shape), (len(IDS), 128))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(logits).all()))
        # not degenerate: rows differ and the logits have some spread
        self.assertGreater(float(logits.std()), 0.1)
        self.assertGreater(float((logits[1] - logits[2]).abs().max()), 1e-3)

    def test_causal(self):
        full = nc.forward(self.c, self.w, IDS)
        for k in (3, 9):
            part = nc.forward(self.c, self.w, IDS[:k])
            torch.testing.assert_close(full[:k], part, atol=1e-5, rtol=0)

    def test_incremental_equals_full(self):
        full = nc.forward(self.c, self.w, IDS)
        dec = nc.Decoder(self.c, self.w)
        steps = torch.stack([dec.step(t) for t in IDS])
        torch.testing.assert_close(steps, full, atol=1e-4, rtol=0)

    def test_indexer_selection_active(self):
        sparse = nc.forward(self.c, self.w, IDS)
        c = dict(self.c, index_topk=10**9)
        dense = nc.forward(c, self.w, IDS)
        k = self.c["index_topk"]
        torch.testing.assert_close(sparse[:k], dense[:k], atol=1e-5, rtol=0)
        self.assertGreater(float((sparse[k:] - dense[k:]).abs().max()), 1e-4)

    def test_gdp_single_step_no_decay_is_delta_rule(self):
        # state S [value, key]; S k = [1, 3]; S - (S k - v) k^T with k = [1, 0], v = [5, 6]
        S = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        k = torch.tensor([[1.0, 0.0]])        # [householder = 1, key]
        v = torch.tensor([[5.0, 6.0]])        # [householder = 1, value]
        beta = torch.tensor([1.0])
        q = torch.tensor([0.0, 1.0])
        S_new, out = nc.gdp_token_update(S, q, k, v, g=0.0, beta=beta, scale=1.0)
        torch.testing.assert_close(S_new, torch.tensor([[5.0, 2.0], [6.0, 4.0]]))
        torch.testing.assert_close(out, torch.tensor([2.0, 4.0]))   # S_new q
        self.assertEqual(S[0, 0].item(), 1.0)                       # input left alone


if __name__ == "__main__":
    unittest.main()
