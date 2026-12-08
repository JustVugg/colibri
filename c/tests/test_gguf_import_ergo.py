#!/usr/bin/env python3
"""coli import's two kinds of Amazon Ergo GGUF.

llama.cpp's converter writes the residual gates folded (the norm after a branch times sig(w),
the residual's scale as the tensor, attn_resid_scale) and the layer kinds as a sliding-window
pattern; its tokenizer is "llama" with scores only. antirez's DwarfStar GGUF (antirez/ergo-gguf)
keeps the gates as released (attn_residual), names the layer kinds by a global period, lists its
calibrated hottest experts, and types its tokenizer "bpe" with Ergo's pre-tokenizer and the
merges. The config and the tokenizer files each gives are held here; the real files were checked
against the release (docs/ergo.md).
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))

import gguf_import  # noqa: E402

LAYERS, HIDDEN, VOCAB = 8, 64, 300


def meta(**extra):
    m = {
        "ergo.block_count": LAYERS, "ergo.embedding_length": HIDDEN, "ergo.attention.head_count": 4,
        "ergo.attention.head_count_kv": 2, "ergo.attention.key_length": HIDDEN // 4,
        "ergo.leading_dense_block_count": 1, "ergo.feed_forward_length": 256,
        "ergo.expert_feed_forward_length": 32, "ergo.expert_shared_feed_forward_length": 64,
        "ergo.expert_count": 16, "ergo.expert_used_count": 4, "ergo.expert_weights_scale": 2.0,
        "ergo.attention.layer_norm_rms_epsilon": 1e-12, "ergo.rope.freq_base": 1e6,
        "ergo.attention.sliding_window": 8,
    }
    m.update(extra)
    return m


def tensors(gate):
    t = {"token_embd.weight": {"dims": [HIDDEN, VOCAB]}, "output.weight": {"dims": [HIDDEN, VOCAB]}}
    for i in range(LAYERS):
        t[f"blk.{i}.{gate}.weight"] = {"dims": [HIDDEN]}
    return t


class ErgoConfigTest(unittest.TestCase):

    def test_llama_cpp_gguf_has_folded_gates_and_a_pattern(self):
        pattern = [i % 4 != 3 for i in range(LAYERS)]
        cfg, layers = gguf_import.ergo_config(meta(**{"ergo.attention.sliding_window_pattern": pattern}),
                                              tensors("attn_resid_scale"))
        self.assertEqual(layers, LAYERS)
        self.assertEqual(cfg["residual_gates"], "folded")
        self.assertEqual(cfg["layer_types"], ["sliding_attention" if p else "full_attention" for p in pattern])
        self.assertNotIn("expert_preload_order", cfg)

    def test_dwarfstar_gguf_keeps_the_released_gates(self):
        order = [3 * 16 + 5, 7 * 16 + 0, 1 * 16 + 15]
        cfg, _ = gguf_import.ergo_config(meta(**{"ergo.attention.global_period": 4,
                                                 "ergo.expert_preload_order": order}),
                                         tensors("attn_residual"))
        self.assertNotIn("residual_gates", cfg)
        self.assertEqual(cfg["layer_types"], ["full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
                                              for i in range(LAYERS)])
        self.assertEqual(cfg["expert_preload_order"], order)

    def test_refuses_what_it_cannot_tell(self):
        with self.assertRaises(SystemExit):   # neither a pattern nor a period
            gguf_import.ergo_config(meta(), tensors("attn_residual"))
        with self.assertRaises(SystemExit):   # neither kind of residual gate
            gguf_import.ergo_config(meta(**{"ergo.attention.global_period": 4}), tensors("attn_norm"))


class ErgoTokenizerTest(unittest.TestCase):

    def tokenizer_meta(self, model, **extra):
        toks = ["<pad>", "<eos>", "<bos>", "<unk>", "<ctrl0>", "▁▁"] + [f"<0x{b:02X}>" for b in range(256)] \
            + ["a", "b", "ab", "▁a"]
        types = [3, 3, 3, 3, 3, 4] + [6] * 256 + [1, 1, 1, 1]
        m = {"tokenizer.ggml.tokens": toks, "tokenizer.ggml.token_type": types, "tokenizer.ggml.model": model,
             "tokenizer.ggml.merges": ["a b", "▁ a"], "tokenizer.ggml.bos_token_id": 2,
             "tokenizer.ggml.eos_token_id": 4, "tokenizer.ggml.unknown_token_id": 3}
        m.update(extra)
        return m

    def test_dwarfstar_bpe_is_the_sentencepiece_form(self):
        tok, _, gen = gguf_import.tokenizer_files(self.tokenizer_meta("bpe", **{"tokenizer.ggml.pre": "ergo"}))
        self.assertEqual(tok["normalizer"]["content"], "▁")
        self.assertIsNone(tok["pre_tokenizer"])
        self.assertTrue(tok["model"]["byte_fallback"])
        added = {a["content"]: (a["normalized"], a["special"]) for a in tok["added_tokens"]}
        self.assertEqual(added["<ctrl0>"], (False, True))
        self.assertEqual(added["▁▁"], (True, False))
        self.assertIn(4, gen["eos_token_id"])

    def test_other_bpe_models_stay_refused(self):
        with self.assertRaises(SystemExit):
            gguf_import.tokenizer_files(self.tokenizer_meta("bpe", **{"tokenizer.ggml.pre": "other"}))


if __name__ == "__main__":
    unittest.main()
