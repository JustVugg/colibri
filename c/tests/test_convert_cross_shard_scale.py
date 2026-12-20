"""Un checkpoint ri-shardato (un re-save della release) puo' mettere un peso FP8 e il suo
`_scale_inv` in DUE shard diversi: l'indice (model.safetensors.index.json) dice dove sta
ogni tensore, ma dequant() leggeva la scala solo dallo shard del peso e falliva.

EN: a re-saved checkpoint can split an FP8 weight from its `_scale_inv` across shard
files. dequant() read the scale only from the weight's own shard and failed on such a
checkpoint. These tests cover the three cases: the scale in ANOTHER shard (resolved via
_SCALE_MAP, the failing case before), the scale in the SAME shard (the map must not even
be consulted), and the scale NOWHERE (the same loud failure as before). Plus the map
builder: _scale_map_from_index() keeps only `*_scale_inv` entries, as absolute paths,
and returns {} without an index -- the "nothing changes" contract.
"""
import json
import os
import sys
import tempfile
import unittest

try:
    import numpy  # noqa: F401 -- il modulo del convertitore lo importa in testa
except ImportError:
    raise unittest.SkipTest("numpy not installed")
try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError:
    raise unittest.SkipTest("torch/safetensors not installed")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import convert_fp8_to_int4 as conv  # noqa: E402


def write_shards(tmpdir, split):
    """shard_a: il peso FP8 [128,128] tutto 1.0; la scala [[3.0]] in shard_b (split=True)
    o accanto al peso in shard_a (split=False). EN: weight in shard_a; scale in shard_b
    when split, else next to the weight."""
    w = torch.ones(128, 128).to(torch.float8_e4m3fn)
    sc = torch.tensor([[3.0]], dtype=torch.float32)
    a = {"t.weight": w}
    b = {"t.weight_scale_inv": sc}
    if not split:
        a.update(b)
    save_file(a, os.path.join(tmpdir, "shard_a.safetensors"))
    if split:
        save_file(b, os.path.join(tmpdir, "shard_b.safetensors"))


class CrossShardScale(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cross_shard_")
        self.dir = self._tmp.name
        conv._SCALE_MAP = {}
        conv._SCALE_CACHE = {}

    def tearDown(self):
        conv._SCALE_MAP = {}
        conv._SCALE_CACHE = {}
        self._tmp.cleanup()

    def dequant_weight(self):
        with safe_open(os.path.join(self.dir, "shard_a.safetensors"), framework="pt") as f:
            return conv.dequant(f, "t.weight", set(f.keys()))

    def test_scale_in_another_shard_is_followed(self):
        # Il caso che falliva: la scala NON e' nello shard del peso, la mappa sa dove sta.
        # EN: the failing case -- the scale is NOT in the weight's shard; the map knows.
        write_shards(self.dir, split=True)
        conv._SCALE_MAP = {"t.weight_scale_inv": os.path.join(self.dir, "shard_b.safetensors")}
        out = self.dequant_weight()
        self.assertEqual(out.shape, (128, 128))
        self.assertEqual(out.dtype, numpy.float32)
        # peso tutto-1.0 (esatto in e4m3) per la scala 3.0 -> tutto 3.0
        numpy.testing.assert_allclose(out, 3.0, atol=1e-6)
        # la risoluzione e' davvero passata da shard_b (l'handle e' in cache)
        self.assertEqual(list(conv._SCALE_CACHE),
                         [os.path.join(self.dir, "shard_b.safetensors")])

    def test_colocated_scale_ignores_the_map(self):
        # Scala accanto al peso: la mappa (qui avvelenata con un percorso inesistente)
        # non va nemmeno consultata. EN: co-located scale -- the (poisoned) map must
        # not even be consulted.
        write_shards(self.dir, split=False)
        conv._SCALE_MAP = {"t.weight_scale_inv": os.path.join(self.dir, "missing.safetensors")}
        out = self.dequant_weight()
        numpy.testing.assert_allclose(out, 3.0, atol=1e-6)
        self.assertEqual(conv._SCALE_CACHE, {})

    def test_scale_nowhere_still_fails_loudly(self):
        # Senza mappa e senza scala: lo stesso fallimento rumoroso di prima.
        # EN: no map, no scale anywhere -- the same loud failure as before.
        w = torch.ones(128, 128).to(torch.float8_e4m3fn)
        save_file({"t.weight": w}, os.path.join(self.dir, "shard_a.safetensors"))
        with self.assertRaises(Exception):
            self.dequant_weight()

    def test_scale_map_from_index(self):
        # Solo le voci *_scale_inv, come percorsi assoluti; {} senza indice.
        # EN: only *_scale_inv entries, absolute paths; {} without an index.
        self.assertEqual(conv._scale_map_from_index(self.dir), {})
        idx = {"weight_map": {"t.weight": "shard_a.safetensors",
                              "t.weight_scale_inv": "shard_b.safetensors"}}
        with open(os.path.join(self.dir, "model.safetensors.index.json"), "w") as fh:
            json.dump(idx, fh)
        self.assertEqual(conv._scale_map_from_index(self.dir),
                         {"t.weight_scale_inv": os.path.join(self.dir, "shard_b.safetensors")})


if __name__ == "__main__":
    unittest.main()
