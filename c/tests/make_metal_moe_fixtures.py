"""Deterministic random GGUFs for testing Metal expert scheduling, not model quality."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import gguf
import numpy as np

HERE = Path(__file__).resolve().parent
TOKENIZER = HERE / "tok_gpt2_tiny.json"
VOCAB = json.loads(TOKENIZER.read_text())["model"]["vocab"]


def qwen(path, wide=False, arch="qwen4exp"):
    rng = np.random.default_rng(128)
    h, hidden, inter, layers, experts = 2, 512, 256, 8, 64
    if wide:
        hidden = inter = 1024
    width, rank, dim = h * hidden, 64, 64
    w = gguf.GGUFWriter(str(path), arch)
    p = arch + "."
    for key, value in {
        "block_count": layers, "context_length": 4096, "embedding_length": hidden,
        "attention.head_count": hidden // dim, "attention.head_count_kv": 2, "attention.key_length": dim,
        "full_attention_interval": 1, "attention.indexer.key_length": dim,
        "attention.indexer.head_count": 2, "attention.indexer.top_k": 128,
        "ssm.time_step_rank": 4, "ssm.group_count": 4, "ssm.inner_size": 256,
        "ssm.state_size": 64, "ssm.conv_kernel": 4, "expert_feed_forward_length": inter,
        "expert_count": experts, "expert_used_count": 8, "hyper_connection.count": h,
        "hyper_connection.low_rank": rank, "ple.ngram_size": 3, "ple.heads_per_ngram": 2,
        "ple.conv_kernel": 4, "embedding_length_per_layer_input": 64,
    }.items():
        w.add_uint32(p + key, value)
    w.add_array(p + "attention.compress_ratios", [4] * layers)
    w.add_array(p + "ple.layers", [1])
    for name, values in {"layer_multipliers": [3, 5, 7], "head_vocab_sizes": [127] * 4,
                         "head_offsets": [0, 127, 254, 381]}.items():
        w.add_key_value(p + "ple." + name, values, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT64)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen4")
    w.add_token_list(sorted(VOCAB, key=VOCAB.get) + ["<|endoftext|>"])
    w.add_token_types([1] * len(VOCAB) + [3])
    w.add_eos_token_id(len(VOCAB))

    def add(name, *shape):
        a = rng.standard_normal(shape, dtype=np.float32) * np.float32(0.03)
        if wide and "norm" not in name:
            a *= np.float32(0.7)
        if name == "token_embd":
            a *= 20
        if "norm" in name:
            a += 1
        if name == "output":
            a[-1] = 0
        if "_exps" in name:
            qt = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name + ".weight", gguf.quants.quantize(a, qt), raw_dtype=qt)
        else:
            w.add_tensor(name + ".weight", a)

    def hc(prefix):
        add(prefix + "norm", width)
        add(prefix + "down", rank, width)
        add(prefix + "up", width, rank)

    add("token_embd", len(VOCAB) + 1, hidden)
    add("output", len(VOCAB) + 1, hidden)
    hc("output_hc_")
    add("per_layer_token_embd", 508, 64)
    for i in range(layers):
        b = f"blk.{i}."
        for part in ["attn", "ffn"]:
            hc(b + f"hc_{part}_")
            add(b + f"hc_{part}_inject", h, width)
        for part, rows in [("attn_q", 2*hidden), ("attn_k", 128), ("attn_v", 128), ("attn_output", hidden),
                           ("indexer.q_proj", 128), ("indexer.k_proj", 64), ("ffn_gate_inp", experts)]:
            add(b + part, rows, hidden)
        for part in ["attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm"]:
            add(b + part, dim)
        for part in ["gate", "up", "down"]:
            shape = (hidden, inter) if part == "down" else (inter, hidden)
            add(b + f"ffn_{part}_shexp", *shape)
            add(b + f"ffn_{part}_exps", experts, *shape)
        add(b + "ffn_gate_inp_shexp", hidden)
        if i == 1:
            add(b + "ple_key", width, 256)
            add(b + "ple_value", hidden, 256)
            for key in ["key", "query", "conv"]:
                add(b + "ple_norm_" + key, width)
            add(b + "ple_conv1d", width, 4)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def inkling(path):
    import test_gguf_import as fixture
    g = fixture.INK2
    g.update(D=256, E=32, K=4, I=256, H=8, V=len(VOCAB)+3, UV=len(VOCAB))
    weights = fixture.ink2_weights(np.random.default_rng(11), g)
    fixture.write_inkling2(path, weights, "Q8_0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("engine", choices=("qwen38", "inkling"))
    parser.add_argument("--wide", action="store_true", help="Qwen with 1024-wide hidden and expert layers")
    parser.add_argument("--qwen4", action="store_true", help="write the qwen4moe architecture label")
    args = parser.parse_args()
    if (args.wide or args.qwen4) and args.engine != "qwen38":
        parser.error("--wide and --qwen4 require qwen38")
    args.directory.mkdir(parents=True, exist_ok=True)
    src = args.directory / (args.engine + ".gguf")
    dst = src.with_suffix(".colibri")
    if args.engine == "qwen38":
        qwen(src, args.wide, "qwen4moe" if args.qwen4 else "qwen4exp")
    else:
        inkling(src)
    subprocess.run([sys.executable, HERE.parent / "tools/gguf_import.py", src, dst, "--mode", "link"], check=True)
    tokenizer = json.loads(TOKENIZER.read_text())
    tokenizer["model"]["merges"] = [" ".join(pair) for pair in tokenizer["model"]["merges"]]
    (dst / "tokenizer.json").write_text(json.dumps(tokenizer))
