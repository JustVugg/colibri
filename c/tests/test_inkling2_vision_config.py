"""#3376: the Inkling-2 vision tower checks vision_config before it divides by it and every
tensor it reads against the size the config implies.

A config that disagrees with its tensors (an edited config.json, another variant's mmproj)
used to write past class_embedding, read past cls_position_embedding and the position table,
and "num_attention_heads": 0 died with SIGFPE. Each now stops the load with a message naming
the field or the tensor. The fixture is test_gguf_import's tiny tower as a safetensors
snapshot under the checkpoint's names (numpy and gguf-py, no download).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gguf_import import INK2V, INKLING, gguf, write_inkling2_pair  # noqa: E402


@unittest.skipIf(gguf is None, "gguf-py (pip install gguf) is not installed")
@unittest.skipUnless(INKLING.is_file(), "inkling is not built")
class Inkling2VisionConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _, cls.snap = write_inkling2_pair(cls.tmp.name, vision=True)
        cls.config = json.loads((cls.snap / "config.json").read_text())
        cls.ref = Path(cls.tmp.name) / "ref.json"
        prompt = [5, 77, 13, 201]
        cls.ref.write_text(json.dumps({"prompt_ids": prompt, "full_ids": prompt + [0, 0]}))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def load(self, **vision):
        """The engine on the snapshot with vision_config's fields replaced: (exit code, output)."""
        cfg = json.loads(json.dumps(self.config))
        cfg["vision_config"].update(vision)
        (self.snap / "config.json").write_text(json.dumps(cfg))
        try:
            p = subprocess.run([str(INKLING), "4", "0", str(self.ref)], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=300,
                               env=dict(os.environ, SNAP=str(self.snap), NOGPU="1", OMP_NUM_THREADS="2"))
        finally:
            (self.snap / "config.json").write_text(json.dumps(self.config))
        return p.returncode, p.stdout.decode("utf-8", "replace")

    def test_the_fixture_loads(self):
        _, out = self.load()   # the oracle's exit code compares tokens against a made-up reference
        self.assertIn("[inkling2] vision tower:", out)
        self.assertIn("C engine", out, out[-2000:])

    def test_a_config_it_cannot_divide_by_is_refused(self):
        for field, value in (("num_attention_heads", 0), ("num_attention_heads", 3), ("hidden_size", 0),
                             ("posemb_grid_size", 0), ("native_patch_size", 0), ("adapter_merge_size", 0)):
            with self.subTest(**{field: value}):
                rc, out = self.load(**{field: value})
                self.assertEqual(rc, 1, out[-2000:])   # an exit, not a crash (SIGFPE, 0xC0000094)
                self.assertIn("inkling2 vision: vision_config out of range", out)
                self.assertNotIn("C engine", out)

    def test_a_tensor_shorter_than_the_config_is_refused(self):
        D, G, I, PROJ = INK2V["D"], INK2V["G"], INK2V["I"], INK2V["PROJ"]
        for vision, tensor in (({"posemb_grid_size": G + 1}, "position_embedding"),
                               ({"hidden_size": 2 * D}, "patch_embedding.weight"),
                               ({"intermediate_size": 2 * I}, "layers.0.mlp.c_fc.weight"),
                               ({"projection_hidden_dim": 2 * PROJ}, "proj_in.weight")):
            with self.subTest(**vision):
                rc, out = self.load(**vision)
                self.assertEqual(rc, 1, out[-2000:])
                self.assertIn(tensor, out)
                self.assertIn("config implies", out)
                self.assertNotIn("C engine", out)


if __name__ == "__main__":
    unittest.main()
