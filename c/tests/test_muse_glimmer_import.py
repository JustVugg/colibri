"""Muse-Glimmer's GGUF import: the arch is recognized, the config the engine, the planner and
the gateway read is the model's, and only the muse-glimmer.* keys say so.

The config is checked two ways: from a metadata dict in the shape llama.cpp's converter writes
for Muse-Glimmer-1.5-30B (52 layers, [S,S,S,G] x 13, the softcap and the output multiplier),
which runs anywhere, and — when the real GGUF is on disk — from its header alone, so the pinned
figures are the published file's, not a fixture's. The llama.* namespace must not leak in: a
file that only carries llama.* keys is refused, and llama.* keys beside muse-glimmer.* ones are
passed over.
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

REAL_GGUF = Path("/home/jonny5/Git/colibri-models/Muse-Glimmer-1.5-30B-GGUF/"
                 "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")

P = "muse-glimmer."
LAYERS = 52
PATTERN = [1, 1, 1, 0] * 13          # sliding, sliding, sliding, global — 39 SWA + 13 global
THETA, SOFTCAP, OUT_MULT = 500000.0, 20.0, 0.1961161345243454
VOCAB, HIDDEN, HEADS, KV_HEADS, HEAD_DIM, FFN, WINDOW = 202048, 6656, 32, 2, 128, 19968, 2048
BOS, EOS, PAD = 200000, 200001, 200018
BLK0 = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "attn_q_norm", "attn_k_norm",
        "attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm",
        "ffn_gate", "ffn_up", "ffn_down")


def meta(**over):
    """The muse-glimmer.* keys as llama.cpp's converter writes them for the 30B, plus the
    tokenizer's; over: keys to replace (a "llama."-prefixed one adds a foreign key)."""
    m = {P + k: v for k, v in {
        "block_count": LAYERS, "embedding_length": HIDDEN, "feed_forward_length": FFN,
        "attention.head_count": HEADS, "attention.head_count_kv": KV_HEADS,
        "attention.key_length": HEAD_DIM, "attention.value_length": HEAD_DIM,
        "attention.sliding_window": WINDOW, "attention.sliding_window_pattern": PATTERN,
        "attention.layer_norm_rms_epsilon": 1e-5, "context_length": 1048576,
        "rope.freq_base": THETA, "final_logit_softcapping": SOFTCAP, "logit_scale": OUT_MULT,
    }.items()}
    m.update({"tokenizer.ggml.bos_token_id": BOS, "tokenizer.ggml.eos_token_id": EOS,
              "tokenizer.ggml.padding_token_id": PAD})
    m.update(over)
    return m


def tensors(with_output=True):
    """The tensor names the builder checks: the embedding (its columns are the vocab) and
    blk.0's weights; with_output: the head beside them (the 30B ships one untied)."""
    t = {"token_embd.weight": {"dims": [HIDDEN, VOCAB]}}
    if with_output:
        t["output.weight"] = {"dims": [HIDDEN, VOCAB]}
    t.update({f"blk.0.{k}.weight": {"dims": [1, 1]} for k in BLK0})
    return t


class ArchDetection(unittest.TestCase):
    """The importer knows the arch: 'muse-glimmer' in ARCHES, to the glimmer builder."""
    def test_arch_maps_to_the_glimmer_builder(self):
        import tools.gguf_import as gi
        self.assertIn("muse-glimmer", gi.ARCHES)
        self.assertIs(gi.ARCHES["muse-glimmer"], gi.muse_glimmer_config)


class GlimmerConfig(unittest.TestCase):
    """The config.json the builder emits, from the converter's metadata: the layer kinds and
    their thetas, the softcap and the multiplier, the shapes, the tokenizer's ids."""
    def setUp(self):
        import tools.gguf_import as gi
        self.gi = gi
        self.cfg, self.layers = gi.muse_glimmer_config(meta(), tensors())

    def test_layer_types_and_rope_thetas(self):
        want = ["sliding_attention" if s else "full_attention" for s in PATTERN]
        self.assertEqual(self.layers, LAYERS)
        self.assertEqual(self.cfg["num_hidden_layers"], LAYERS)
        self.assertEqual(self.cfg["layer_types"], want)
        self.assertEqual(sum(t == "sliding_attention" for t in self.cfg["layer_types"]), 39)
        self.assertEqual(sum(t == "full_attention" for t in self.cfg["layer_types"]), 13)
        theta = self.cfg["layer_rope_theta"]
        self.assertEqual(len(theta), LAYERS)
        self.assertEqual([t for t, kind in zip(theta, self.cfg["layer_types"]) if kind == "sliding_attention"],
                         [THETA] * 39)
        self.assertEqual([t for t, kind in zip(theta, self.cfg["layer_types"]) if kind == "full_attention"],
                         [0.0] * 13)
        self.assertEqual(self.cfg["rope_theta"], THETA)
        self.assertEqual(self.cfg["sliding_window"], WINDOW)

    def test_logits_and_shapes(self):
        self.assertEqual(self.cfg["model_type"], "muse_glimmer_text")
        self.assertEqual(self.cfg["final_logit_softcapping"], SOFTCAP)
        self.assertAlmostEqual(self.cfg["output_multiplier"], 0.19611613, places=7)
        self.assertEqual(self.cfg["vocab_size"], VOCAB)
        self.assertEqual(self.cfg["hidden_size"], HIDDEN)
        self.assertEqual(self.cfg["num_attention_heads"], HEADS)
        self.assertEqual(self.cfg["num_key_value_heads"], KV_HEADS)
        self.assertEqual(self.cfg["head_dim"], HEAD_DIM)
        self.assertEqual(self.cfg["intermediate_size"], FFN)
        self.assertFalse(self.cfg["tie_word_embeddings"])   # the 30B ships output.weight

    def test_tokenizer_ids(self):
        self.assertEqual(self.cfg["bos_token_id"], BOS)
        self.assertEqual(self.cfg["eos_token_id"], EOS)
        self.assertEqual(self.cfg["pad_token_id"], PAD)

    def test_a_file_without_the_glimmer_keys_is_refused(self):
        for missing in (P + "block_count", P + "rope.freq_base", P + "final_logit_softcapping"):
            m = meta()
            del m[missing]
            with self.assertRaises(SystemExit, msg=missing):
                self.gi.muse_glimmer_config(m, tensors())

    def test_a_file_without_the_embedding_is_refused(self):
        t = tensors()
        del t["token_embd.weight"]
        with self.assertRaises(SystemExit):
            self.gi.muse_glimmer_config(meta(), t)


class LlamaNamespaceIgnored(unittest.TestCase):
    """Only the muse-glimmer.* keys are read: a file that carries llama.* keys alone is not a
    Muse-Glimmer file, and llama.* keys beside them change nothing."""
    def setUp(self):
        import tools.gguf_import as gi
        self.gi = gi

    def test_llama_keys_alone_are_refused(self):
        m = {k.replace(P, "llama."): v for k, v in meta().items() if k.startswith(P)}
        with self.assertRaises(SystemExit):
            self.gi.muse_glimmer_config(m, tensors())

    def test_llama_keys_beside_the_glimmer_ones_are_passed_over(self):
        m = meta(**{"llama.block_count": 7, "llama.embedding_length": 999, "llama.rope.freq_base": 10000.0,
                    "llama.final_logit_softcapping": 50.0, "llama.logit_scale": 1.0})
        cfg, layers = self.gi.muse_glimmer_config(m, tensors())
        self.assertEqual((layers, cfg["num_hidden_layers"]), (LAYERS, LAYERS))
        self.assertEqual((cfg["hidden_size"], cfg["rope_theta"]), (HIDDEN, THETA))
        self.assertEqual((cfg["final_logit_softcapping"], cfg["output_multiplier"]), (SOFTCAP, OUT_MULT))
        self.assertEqual((cfg["bos_token_id"], cfg["eos_token_id"]), (BOS, EOS))


@unittest.skipUnless(REAL_GGUF.exists(), f"{REAL_GGUF} is not on this machine")
class PublishedFile(unittest.TestCase):
    """The published UD-Q4_K_XL file's own header (no tensor is read): the figures above are
    the file's, and its tokenizer holds the vocabulary the config says."""
    def test_header(self):
        import tools.gguf_import as gi
        from gguf_reader import GGUFReader
        with GGUFReader(str(REAL_GGUF), header_only=True) as r:
            m, t = r.metadata, {x["name"]: x for x in r.tensors}
        self.assertEqual(m["general.architecture"], "muse-glimmer")
        cfg, layers = gi.muse_glimmer_config(m, t)
        self.assertEqual((layers, cfg["model_type"]), (LAYERS, "muse_glimmer_text"))
        self.assertEqual((cfg["vocab_size"], cfg["hidden_size"], cfg["num_hidden_layers"]), (VOCAB, HIDDEN, LAYERS))
        self.assertEqual((cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]), (HEADS, KV_HEADS, HEAD_DIM))
        self.assertEqual(cfg["layer_types"], ["sliding_attention" if s else "full_attention" for s in PATTERN])
        theta = cfg["layer_rope_theta"]
        self.assertEqual(theta.count(THETA), 39)
        self.assertEqual(theta.count(0.0), 13)
        self.assertEqual(cfg["final_logit_softcapping"], SOFTCAP)
        self.assertAlmostEqual(cfg["output_multiplier"], 0.19611613, places=7)
        self.assertEqual((cfg["bos_token_id"], cfg["eos_token_id"], cfg["pad_token_id"]), (BOS, EOS, PAD))
        self.assertEqual(len(m["tokenizer.ggml.tokens"]), VOCAB)


if __name__ == "__main__":
    unittest.main()
