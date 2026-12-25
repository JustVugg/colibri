"""The prefix store on NemoChonk (prefix_store.h, nemochonk.c's nc_ps_*): prompts read are kept by content, and a
later request that starts with one reads only what follows, with the logits a fresh read gives.

The GDP blocks' state cannot be wound back, so a conversation resumes from a checkpoint: where a prompt's messages
start ([INST]), or where a conversation stood when another took the slot. Each scenario against a fresh engine
answering the same request alone, every step's top five logits:

- a new conversation on the first one's system prompt takes the checkpoint where that prompt ends;
- a conversation back after another one took the slot takes the one left at its reply's end, or, when the client
  sends the reply back without its reasoning, at its last prompt's end;
- a budget too small for anything, COLI_PREFIX_STORE=0 and COLI_KV_PREFIX=0 keep and take nothing.

The fixture is a random model in the engine's own container (tools/convert_nemochonk_int4.py's layout: int4 groups
of 64, the int8 head, MXFP4 experts), written here with the standard library alone. Its indexer keeps 24 keys, so
every prompt also reads the indexer's cache. NC_TEST_CUDA=1 runs it on the card of an engine built with CUDA=1,
NC_TEST_METAL=1 on an Apple GPU (`make nemochonk NC_GPU_DLL=1 libnemochonk_metal.dylib`).
"""
import array
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_serve_harness import PrefixReuseContract, ServeEngine, byte_level_vocab  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / ("nemochonk.exe" if sys.platform == "win32" else "nemochonk")
CUDA = os.environ.get("NC_TEST_CUDA") == "1"
GPU = CUDA or os.environ.get("NC_TEST_METAL") == "1"

VOCAB, DIM, NH, HD, LAT, EINTER, NEXP, TOPK = 320, 128, 16, 256, 64, 128, 512, 4
GH, GDK, GDV, GNH, INH, IHD, ITOPK = 2, 128, 64, 3, 2, 128, 24
PATTERN = "M-M*EME*EM-"      # GDP + dense, GDP alone, attention + MoE, GDP + MoE, attention + MoE, GDP + dense
SPECIAL = {1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]"}


class Container:
    """A safetensors file of random tensors, named and typed as the converter writes them."""

    def __init__(self, seed):
        self.r = random.Random(seed)
        self.t = []

    def f32(self, name, shape, lo, hi):
        n = math.prod(shape)
        self.t.append((name, "F32", shape, array.array("f", (self.r.uniform(lo, hi) for _ in range(n))).tobytes()))

    def dense(self, name, o, i):         # int4, a scale a group of 64; random codes have a deviation of 4.6
        self.t.append((name, "U8", [o, i // 2], self.r.randbytes(o * i // 2)))
        s = 1.0 / (4.6 * math.sqrt(i))
        self.f32(name + ".qs", [o, i // 64], 0.7 * s, 1.3 * s)

    def mxfp4(self, name, o, i):         # 4-bit codes, a power of two a group of 32
        self.t.append((name, "U8", [o, i // 2], self.r.randbytes(o * i // 2)))
        self.t.append((name + "_scale", "U8", [o, i // 32], bytes(122 + (b & 1) for b in self.r.randbytes(o * i // 32))))

    def write(self, path):
        header, off = {}, 0
        for name, dtype, shape, data in self.t:
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
            off += len(data)
        h = json.dumps(header).encode()
        h += b" " * (-len(h) % 8)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h)
            for _, _, _, data in self.t:
                f.write(data)


def write_model(out, seed=3, embedding_dtype="BF16"):
    c = Container(seed)
    embeddings = b"".join(struct.pack("<f", c.r.gauss(0, 1))[2:] for _ in range(VOCAB * DIM))
    if embedding_dtype != "BF16":
        fmt = {"F16": "<e", "F32": "<f"}[embedding_dtype]
        embeddings = b"".join(struct.pack(fmt, struct.unpack("<f", b"\0\0" + bits)[0])
                              for bits, in struct.iter_unpack("2s", embeddings))
    c.t.append(("tok_embeddings.weight", embedding_dtype, [VOCAB, DIM], embeddings))
    c.t.append(("output.weight", "I8", [VOCAB, DIM], c.r.randbytes(VOCAB * DIM)))
    c.f32("output.weight.qs", [VOCAB, 1], 0.004, 0.006)
    c.f32("norm.weight", [DIM], 0.8, 1.2)
    c.f32("wide_residual_readout.read_logit", [3], -1, 1)

    def ffn_streams(p):
        c.f32(p + "ffn_connection.reader.read_logit", [3], -1, 1)
        c.f32(p + "ffn_connection.writer.write_logit", [3], -1, 1)
        c.f32(p + "ffn_connection.writer.discount.retention_logit", [3], 0, 2)
        c.f32(p + "ffn_norm.weight", [DIM], 0.8, 1.2)

    for i, kind in enumerate(PATTERN):
        p = f"layers.{i}."
        if kind in "M*":
            a = p + "attention."
            c.f32(p + "attention_connection.reader.read_logit", [3], -1, 1)
            c.f32(p + "attention_connection.writer.write_logit", [3], -1, 1)
            c.f32(p + "attention_connection.writer.discount.retention_logit", [3], 0, 2)
            c.f32(p + "attention_norm.weight", [DIM], 0.8, 1.2)
        if kind == "M":
            for name, o in (("wq", GH * GDK), ("wk", GH * GDK * GNH), ("wv", GH * GDV * GNH), ("wo_gate", GH * GDV)):
                c.dense(a + name + ".weight", o, DIM)
            c.dense(a + "wo.weight", DIM, GH * GDV)
            c.f32(a + "w_decay.weight", [GH, DIM], -0.1, 0.1)
            c.f32(a + "w_beta.weight", [GH * GNH, DIM], -0.1, 0.1)
            for name, o in (("q", GH * GDK), ("k", GH * GDK * GNH), ("v", GH * GDV * GNH)):
                c.f32(a + name + "_conv1d.weight", [o, 4], -0.6, 0.6)
            c.f32(a + "decay.A_log", [GH], -4, -3)
            c.f32(a + "decay.dt_bias", [GH], -1, 1)
            c.f32(a + "o_norm.weight", [GH * GDV], 0.8, 1.2)
        elif kind == "*":
            c.dense(a + "wq.weight", NH * HD, DIM)
            c.dense(a + "wk.weight", HD, DIM)
            c.dense(a + "wv.weight", HD, DIM)
            c.dense(a + "wo.weight", DIM, NH * HD)
            x = a + "indexer."
            c.dense(x + "wq_b.weight", INH * IHD, DIM)
            c.dense(x + "wk.weight", IHD, DIM)
            c.f32(x + "weights_proj.weight", [INH, DIM], -0.2, 0.2)
            for name, n in (("q_input_norm", DIM), ("k_norm", IHD)):
                c.f32(x + name + ".weight", [n], 0.8, 1.2)
                c.f32(x + name + ".bias", [n], -0.1, 0.1)
        elif kind == "-":
            ffn_streams(p)
            c.dense(p + "ffn.ffn.w1.weight", 256, DIM)
            c.dense(p + "ffn.ffn.w2.weight", DIM, 256)
        else:                            # 'E': its tensors carry its mixer's index
            p = f"layers.{i - 1}."
            ffn_streams(p)
            c.f32(p + "shortcut_moe_reader.read_logit", [3], -1, 1)
            c.f32(p + "shortcut_moe_pre_norm.weight", [DIM], 0.8, 1.2)
            c.f32(p + "gate.weight", [NEXP, DIM], -0.3, 0.3)
            c.f32(p + "router_biases", [NEXP], -0.05, 0.05)
            c.dense(p + "routed_expert_down_proj.weight", LAT, DIM)
            c.dense(p + "routed_expert_up_proj.weight", DIM, LAT)
            c.f32(p + "routed_expert_norm.weight", [LAT], 0.8, 1.2)
            c.dense(p + "shared_experts.w1.weight", 256, DIM)
            c.dense(p + "shared_experts.w2.weight", DIM, 256)
            for e in range(NEXP):
                c.mxfp4(p + f"experts.{e}.w1.weight", EINTER, LAT)
                c.mxfp4(p + f"experts.{e}.w2.weight", LAT, EINTER)
    c.write(out / "model-00001-of-00001.safetensors")
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {name: "model-00001-of-00001.safetensors" for name, _, _, _ in c.t}}), encoding="utf-8")
    (out / "params.json").write_text(json.dumps({
        "dim": DIM, "n_heads": NH, "head_dim": HD, "vocab_size": VOCAB, "norm_eps": 1e-5,
        "squared_relu_tanh_clamp_scale": 16.0, "hybrid_layer_pattern": PATTERN,
        "dsa": {"topk": ITOPK, "n_heads": INH, "head_dim": IHD},
        "moe": {"num_experts_per_tok": TOPK, "num_experts": NEXP, "routed_scale": 1.0},
        "gdp": {"n_qk_heads": GH, "n_v_heads": GH, "qk_head_dim": GDK, "v_head_dim": GDV, "num_householder": GNH},
        "residual": {"wide_residual": {"retention": {"max_forget": 0.5}}},
    }), encoding="utf-8")
    # a byte a token, but the ids the engine gives a meaning; past the bytes, a text to every id
    vocab = {text: tid for text, tid in byte_level_vocab(256).items() if tid not in SPECIAL}
    added = [{"id": tid, "content": text, "special": True} for tid, text in SPECIAL.items()]
    added += [{"id": tid, "content": f"<x{tid}>", "special": False} for tid in range(256, VOCAB)]
    vocab.update({t["content"]: t["id"] for t in added})
    (out / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "added_tokens": added, "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }), encoding="utf-8")


SYSTEM = b"(12+34=46; 7*8=56; 9-3=6; 5*5=25; 3+3=6; 12+34=46;)"
OTHER = b"(40-8=32; 6*6=36; 2+9=11; 8/4=2; 1+1=2; 40-8=32;)"
Q1, Q2, Q3 = b"1+1=2; 2+2=4; 3+3=", b"9*9=81; 8*8=64; 7*7=", b"5-1=4; 6-1=5; 7-1="


def system_turn(system=SYSTEM):
    return b"<s>[SYSTEM_PROMPT]" + system + b"[/SYSTEM_PROMPT]"


def chat(question, system=SYSTEM):
    return system_turn(system) + b"[INST]" + question + b"[/INST]"


def ntok(prompt):
    """The prompt's tokens: a byte each, an added token one."""
    return len(re.sub(rb"<x[0-9]+>|</?s>|\[/?(?:INST|SYSTEM_PROMPT)\]", b"#", prompt))


def logits(log, k=0):
    """Request k's (0-based) [LOGITS] lines, as lists of (id, logit): one starts where the engine says what it reuses."""
    reqs = []
    for line in log.splitlines():
        if line.startswith(("[PREFIX] reusing", "[PREFIX] no reuse")):
            reqs.append([])
        elif line.startswith("[LOGITS]"):
            reqs[-1].append([(int(i), float(v)) for i, v in (t.split(":") for t in line.split()[1:])])
    return reqs[k]


@unittest.skipUnless(ENGINE.exists(), "nemochonk is not built")
class NemochonkEmbeddings(unittest.TestCase):
    def test_embedding_dtypes(self):
        def top(dtype):
            with tempfile.TemporaryDirectory() as directory:
                write_model(Path(directory), embedding_dtype=dtype)
                result = subprocess.run([ENGINE, "--model", directory, "--ids", "1,50,60,70", "-n", "1", "--top", "3"],
                                        env=dict(os.environ, OMP_NUM_THREADS="2", NC_NO_USAGE_SAVE="1"),
                                        capture_output=True, text=True, check=True, timeout=120)
                return next(line for line in result.stdout.splitlines() if "[0] top:" in line)

        expected = top("BF16")
        for dtype in ("F16", "F32"):
            with self.subTest(dtype=dtype):
                self.assertEqual(top(dtype), expected)


class Fixture:
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="nemochonkps_"))
        write_model(cls.dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def spawn(self, log_prefix=True, reuse=True, **env):
        # NC_PF_CPU_ROWS=0: a prompt's missing experts all on the card. By default the CPU computes some, which ones by
        # what the slots held, and its last bits are not the card's: a session's history would show in the logits
        base = {"SNAP": str(self.dir), "SERVE": "1", "CTX": "1024", "OMP_NUM_THREADS": "2", "NC_NO_USAGE_SAVE": "1",
                "COLI_CUDA": "1" if GPU else "0", "NC_CACHE_GB": "0.25", "NC_PCHUNK": "32", "NC_PSUPER": "256", "NC_PF_CPU_ROWS": "0",
                "COLI_PREFIX_STORE_BLOCK": "16", "COLI_PREFIX_STORE_MB": "256", "COLI_LOGIT_DUMP": "1"}
        base.update(env)
        e = ServeEngine(ENGINE, ["8"], base, log_prefix=log_prefix, reuse=reuse)
        timer = threading.Timer(120, e.p.kill)
        timer.daemon = True
        timer.start()
        self.addCleanup(timer.cancel)
        self.addCleanup(e.close)
        return e


@unittest.skipUnless(ENGINE.exists(), "nemochonk is not built")
class NemochonkPrefixReuse(Fixture, PrefixReuseContract, unittest.TestCase):
    """The harness's shared scenarios, on the slot alone: the store has its own below."""

    def spawn(self, log_prefix=True, reuse=True, **env):
        return super().spawn(log_prefix, reuse, **dict({"COLI_PREFIX_STORE": "0"}, **env))


@unittest.skipUnless(ENGINE.exists(), "nemochonk is not built")
class NemochonkPrefixStore(Fixture, unittest.TestCase):
    N = 12

    def same(self, log, k, prompt, out, **env):
        """Request k of a session gave the bytes and the logits a fresh engine gives it alone, the store off."""
        e = self.spawn(**dict({"COLI_PREFIX_STORE": "0"}, **env))
        fresh = e.ask("fresh", prompt, max_tok=self.N)
        want, got = logits(e.close()), logits(log, k)
        self.assertEqual(out, fresh, "bytes differ from a fresh read")
        self.assertTrue(want, "no logits for the request")
        if not GPU:
            self.assertEqual(got, want, "logits differ from a fresh read")
        # the card reads a prompt in chunks: where they are cut moves the last bits
        self.assertEqual([r[0][0] for r in got], [r[0][0] for r in want])
        for g, w in zip(got, want):
            self.assertAlmostEqual(g[0][1], w[0][1], delta=0.05)

    def hits(self, log):
        return [int(a) for a in re.findall(r"\[PREFIX\] (\d+) of \d+ prompt tokens from the store", log)]

    def test_new_conversation_on_the_same_system_prompt(self):
        e = self.spawn()
        a = e.ask("a1", chat(Q1), max_tok=self.N)
        b = e.ask("b1", chat(Q2), max_tok=self.N)
        log = e.close()
        self.assertEqual(self.hits(log), [ntok(system_turn())], log[-3000:])
        self.same(log, 0, chat(Q1), a)
        self.same(log, 1, chat(Q2), b)

    def test_back_after_another_conversation(self):
        e = self.spawn()
        a = e.ask("a1", chat(Q1), max_tok=self.N)
        e.ask("o1", chat(Q2, system=OTHER), max_tok=self.N)    # the slot's rows and state are its own now
        p2 = chat(Q1) + a + b"</s>[INST]" + Q3 + b"[/INST]"
        a2 = e.ask("a2", p2, max_tok=self.N)
        log = e.close()
        self.assertTrue(self.hits(log), log[-3000:])
        self.assertGreaterEqual(self.hits(log)[-1], ntok(chat(Q1)), log[-3000:])
        self.same(log, 2, p2, a2)

    def test_back_without_the_reasoning(self):
        e = self.spawn()
        e.ask("a1", chat(Q1), max_tok=self.N)
        e.ask("o1", chat(Q2, system=OTHER), max_tok=self.N)
        p2 = chat(Q1) + b"six</s>[INST]" + Q3 + b"[/INST]"      # another reply than the one the engine gave
        a2 = e.ask("a2", p2, max_tok=self.N)
        log = e.close()
        self.assertEqual(self.hits(log)[-1:], [ntok(chat(Q1))], log[-3000:])
        self.same(log, 2, p2, a2)

    def test_conversations_taking_turns(self):
        """Three conversations on one slot, each back from the store at every turn: to the last bit what each gives on an
        engine of its own, where it never leaves the slot. On the card too: replies longer than a block, so each goes on
        from where it stood and the same tokens are read in the same pieces."""
        n = 24
        def turns(e, names, first):
            p, asked = dict(first), []
            for turn in range(3):
                for k in names:
                    out = e.ask(f"{k}{turn}", p[k], max_tok=n)
                    asked.append((k, p[k], out))
                    p[k] += out + b"</s>[INST]" + Q3[turn:] + b"[/INST]"
            log = e.close()
            return log, [(k, prompt, out, logits(log, i)) for i, (k, prompt, out) in enumerate(asked)]

        first = {"a": chat(Q1), "b": chat(Q2, system=OTHER), "c": chat(Q3, system=OTHER + SYSTEM)}
        log, together = turns(self.spawn(), "abc", first)
        self.assertEqual(len(self.hits(log)), 6, log[-3000:])   # every turn past the first
        for k in first:
            log, alone = turns(self.spawn(), k, first)
            self.assertEqual(self.hits(log), [])
            self.assertEqual([t for t in together if t[0] == k], alone)
        if not GPU:
            for i, (_, prompt, out, _) in enumerate(together):
                e = self.spawn(COLI_PREFIX_STORE="0")
                self.assertEqual(e.ask("fresh", prompt, max_tok=n), out)
                self.assertEqual(logits(e.close()), together[i][3])

    @unittest.skipUnless(CUDA, "the card's chunked prefill (NC_TEST_CUDA=1)")
    def test_a_prompt_in_chunks_or_without_room_for_them(self):
        """The two ways the card reads a prompt: every scenario above is in chunks; with slots for few experts their
        workspace has no room and the prompt is read a token at a time, not skipped."""
        logs, outs = [], []
        for gb in ("0.25", "0.003"):
            e = self.spawn(NC_CACHE_GB=gb)
            outs.append(e.ask("a1", chat(Q1), max_tok=self.N))
            logs.append(e.close())
        self.assertNotIn("a token at a time", logs[0])
        self.assertIn("a token at a time", logs[1])
        self.same(logs[1], 0, chat(Q1), outs[1], NC_PREFILL="0")
        self.same(logs[0], 0, chat(Q1), outs[0], NC_PREFILL="0")

    def test_nothing_kept_or_taken(self):
        for env in ({"COLI_PREFIX_STORE_MB": "0"}, {"COLI_PREFIX_STORE": "0"}, {"COLI_KV_PREFIX": "0"}):
            with self.subTest(**env):
                e = self.spawn(**env)
                e.ask("a1", chat(Q1), max_tok=self.N)
                b = e.ask("b1", chat(Q2), max_tok=self.N)
                log = e.close()
                self.assertNotIn("from the store", log)
                self.same(log, 1, chat(Q2), b, **env)


if __name__ == "__main__":
    unittest.main()
