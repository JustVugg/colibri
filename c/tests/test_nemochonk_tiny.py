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

The fixture tests run the command line into a temporary directory and check:
  - the GGUF header and tensor table against the layout of the release (keys, names, shapes);
  - the data order: a tensor's bytes are its torch tensor in C order (ggml dims reversed);
  - the ref.json roundtrip: the format c/oracle.h reads, plus the effective seed and override
    that rebuild the weights;
  - --min-gap exits with a message naming the gap when no seed reaches it.

Skipped when torch is missing.
  python3 -m unittest -v tests.test_nemochonk_tiny"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:   # pragma: no cover
    torch = None

if torch is not None:   # the generator exits without torch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import make_nemochonk_tiny as nc
    import gguf_import

TOOL = Path(__file__).resolve().parent.parent / "tools" / "make_nemochonk_tiny.py"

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


@unittest.skipIf(torch is None, "torch is not installed")
class NemochonkTinyFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.ref = cls.out / "ref.json"
        cls.max_new = 6
        cls.proc = subprocess.run(
            [sys.executable, str(TOOL), "--out", str(cls.out), "--emit-ref", str(cls.ref),
             "--max-new", str(cls.max_new), "--min-gap", "0.0"], capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_gguf_header_matches_layout(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        _, readers, meta, tensors = gguf_import.open_model(str(self.out / "model.gguf"), header_only=True)
        for rd in readers:
            self.addCleanup(rd.close)
        c = nc.tiny_config()
        blocks = nc.layer_blocks(c)
        self.assertEqual(meta["general.architecture"], "nemochonk")
        self.assertEqual(meta["nemochonk.hyper_connection.count"], 3)
        self.assertEqual(meta["nemochonk.block_count"], len(blocks))
        self.assertEqual(meta["nemochonk.nextn_predict_layers"], 0)
        self.assertEqual([int(x) for x in meta["nemochonk.attention.head_count_kv"]],
                         [0 if m == "gdp" else 1 for m, _ in blocks])
        self.assertEqual([int(x) for x in meta["nemochonk.feed_forward_length"]],
                         [c["dense_hidden"] if f == "dense" else 0 for _, f in blocks])
        self.assertEqual([int(x) for x in meta["nemochonk.expert_feed_forward_length"]],
                         [c["expert_hidden"] if f == "moe" else 0 for _, f in blocks])
        self.assertEqual(meta["nemochonk.router_bias_space"], "score")
        self.assertEqual(meta["tokenizer.ggml.model"], "gpt2")
        self.assertEqual(meta["tokenizer.ggml.pre"], "tekken-num3")
        self.assertEqual(len(meta["tokenizer.ggml.tokens"]), c["vocab"])
        self.assertEqual([int(x) for x in meta["tokenizer.ggml.token_type"][:3]], [3, 3, 3])
        self.assertEqual(self.expected_dims(c, blocks), {n: list(t["dims"]) for n, t in tensors.items()})
        for t in tensors.values():
            self.assertEqual(t["ggml_type"], 0, t["name"])

    @staticmethod
    def expected_dims(c, blocks):
        """ggml dims (row length first) of every tensor, from the formulas of llama.cpp's
        load_arch_tensors (nemochonk.cpp), independent of random_weights."""
        D, V, S = c["dim"], c["vocab"], c["n_stream"]
        h, d, v, r, k = c["gdp_heads"], c["gdp_qk"] * c["gdp_heads"], c["gdp_v"] * c["gdp_heads"], \
            c["num_householder"], c["conv_kernel"]
        ih, id_ = c["index_heads"], c["index_head_dim"]
        E, L = c["experts"], c["latent"]
        out = {"token_embd.weight": [D, V], "output.weight": [D, V], "output_norm.weight": [D],
               "hc_head_read.weight": [S]}
        for i, (mixer, ffn) in enumerate(blocks):
            p = f"blk.{i}."
            out.update({p + "attn_norm.weight": [D], p + "hc_attn_read.weight": [S],
                        p + "hc_attn_write.weight": [S], p + "hc_attn_mix.weight": [S, S]})
            if mixer == "gdp":
                out.update({p + "attn_q.weight": [D, d], p + "attn_k.weight": [D, d * r],
                            p + "attn_v.weight": [D, v * r], p + "attn_output.weight": [v, D],
                            p + "attn_gate.weight": [D, v], p + "ssm_conv1d.weight": [k, d + r * (d + v)],
                            p + "ssm_alpha.weight": [D, h], p + "ssm_beta.weight": [D, h * r],
                            p + "ssm_a.weight": [h], p + "ssm_dt.bias": [h], p + "ssm_norm.weight": [v]})
            else:
                hd, H = c["head_dim"], c["heads"]
                out.update({p + "attn_q.weight": [D, hd * H], p + "attn_k.weight": [D, hd * c["kv_heads"]],
                            p + "attn_v.weight": [D, hd * c["kv_heads"]], p + "attn_output.weight": [hd * H, D],
                            p + "indexer.q_norm.weight": [D], p + "indexer.q_norm.bias": [D],
                            p + "indexer.k_norm.weight": [id_], p + "indexer.k_norm.bias": [id_],
                            p + "indexer.attn_q_b.weight": [D, id_ * ih], p + "indexer.attn_k.weight": [D, id_],
                            p + "indexer.proj.weight": [D, ih]})
            if ffn == "none":
                continue
            out.update({p + "ffn_norm.weight": [D], p + "hc_ffn_read.weight": [S],
                        p + "hc_ffn_write.weight": [S], p + "hc_ffn_mix.weight": [S, S]})
            if ffn == "dense":
                Fd = c["dense_hidden"]
                out.update({p + "ffn_up.weight": [D, Fd], p + "ffn_down.weight": [Fd, D]})
            else:
                f = c["expert_hidden"]
                out.update({p + "hc_moe_read.weight": [S], p + "ffn_pre_exp_norm.weight": [D],
                            p + "ffn_gate_inp.weight": [D, E], p + "exp_probs_b.bias": [E],
                            p + "ffn_latent_down.weight": [D, L], p + "ffn_latent_up.weight": [L, D],
                            p + "ffn_routed_norm.weight": [L], p + "ffn_up_exps.weight": [L, f, E],
                            p + "ffn_down_exps.weight": [f, L, E], p + "ffn_up_shexp.weight": [D, f],
                            p + "ffn_down_shexp.weight": [f, D]})
        return out

    def test_gguf_data_order(self):
        """The bytes of a tensor are its torch tensor in C order (ggml dims reversed): a row of
        the ggml tensor is the last torch axis."""
        import numpy as np
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        ref = json.loads(self.ref.read_text())
        c = nc.tiny_config()
        w = nc.random_weights(c, ref["seed"])
        _, readers, _, tensors = gguf_import.open_model(str(self.out / "model.gguf"))
        for rd in readers:
            self.addCleanup(rd.close)
        blocks = nc.layer_blocks(c)
        gdp = next(i for i, (m, _) in enumerate(blocks) if m == "gdp")
        moe = next(i for i, (_, f) in enumerate(blocks) if f == "moe")
        attn = next(i for i, (m, _) in enumerate(blocks) if m == "attn")
        names = [f"blk.{gdp}.ssm_conv1d.weight", f"blk.{moe}.ffn_up_exps.weight",
                 f"blk.{attn}.attn_q.weight", f"blk.{gdp}.attn_k.weight", "output.weight"]
        for name in names:
            raw = readers[tensors[name]["part"]].read_tensor(tensors[name])
            got = np.frombuffer(raw, np.float32).reshape(w[name].shape)
            np.testing.assert_array_equal(got, w[name].numpy(), name)
        # non-square, so a transposed write could not pass
        self.assertNotEqual(w[names[2]].shape[0], w[names[2]].shape[1])

    def test_ref_json_roundtrip(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        ref = json.loads(self.ref.read_text())
        prompt, full, tf = ref["prompt_ids"], ref["full_ids"], ref["tf_pred"]
        self.assertEqual(len(full), len(prompt) + self.max_new)
        self.assertEqual(full[:len(prompt)], prompt)
        self.assertEqual(len(tf), len(full))
        c = nc.tiny_config()
        self.assertGreaterEqual(ref["seed"], 20261218)
        self.assertEqual(ref["override"], {})
        c.update(ref["override"])
        w = nc.random_weights(c, ref["seed"])
        ids = list(prompt)
        for _ in range(self.max_new):
            ids.append(int(nc.forward(c, w, ids)[-1].argmax()))
        self.assertEqual(full, ids)
        self.assertEqual(tf, nc.forward(c, w, full).argmax(-1).tolist())
        for i in range(len(prompt) - 1, len(full) - 1):
            self.assertEqual(tf[i], full[i + 1])

    def test_min_gap_enforced(self):
        r = subprocess.run([sys.executable, str(TOOL), "--out", str(self.out / "x"), "--emit-ref",
                            str(self.out / "x.json"), "--max-new", "2", "--min-gap", "1e9"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("gap", r.stderr + r.stdout)


if __name__ == "__main__":
    unittest.main()
