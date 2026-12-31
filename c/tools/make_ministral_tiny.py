#!/usr/bin/env python3
"""Write the tiny Ministral 3 checkpoint used by tests/test_ministral_tiny.py.

    python3 tools/make_ministral_tiny.py --output ./ministral_tiny_model

Standard library only, and the same bytes on every platform. The reference answers in
ministral_tiny/ref.json come from transformers, run once on this checkpoint:

    python3 tools/make_ministral_tiny.py --output /tmp/m --reference ministral_tiny/ref.json
"""
import argparse
import array
import json
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_edge_tiny_tokenizer import byte_symbols  # noqa: E402

VOCAB, HIDDEN, INTER, LAYERS, HEADS, KV, HD = 512, 96, 160, 3, 8, 2, 32
SPECIALS = ["<s>", "</s>", "[INST]", "[/INST]"]          # ids 256..
PROMPT = [256] + [3 + (i * 37) % 250 for i in range(89)]


def config():
    text = dict(
        model_type="ministral3", vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER,
        num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV, head_dim=HD,
        hidden_act="silu", tie_word_embeddings=True, max_position_embeddings=4096,
        rms_norm_eps=1e-5, bos_token_id=256, eos_token_id=257,
        rope_parameters=dict(rope_type="yarn", rope_theta=1e6, factor=16.0,
                             original_max_position_embeddings=16, beta_fast=4.0, beta_slow=1.0,
                             mscale=1.0, mscale_all_dim=1.0, llama_4_scaling_beta=0.5))
    return dict(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"],
                tie_word_embeddings=True, text_config=text)


def tensors():
    attn = HEADS * HD
    yield "language_model.model.embed_tokens.weight", [VOCAB, HIDDEN]
    for i in range(LAYERS):
        p = f"language_model.model.layers.{i}."
        yield p + "input_layernorm.weight", [HIDDEN]
        yield p + "self_attn.q_proj.weight", [attn, HIDDEN]
        yield p + "self_attn.k_proj.weight", [KV * HD, HIDDEN]
        yield p + "self_attn.v_proj.weight", [KV * HD, HIDDEN]
        yield p + "self_attn.o_proj.weight", [HIDDEN, attn]
        yield p + "post_attention_layernorm.weight", [HIDDEN]
        yield p + "mlp.gate_proj.weight", [INTER, HIDDEN]
        yield p + "mlp.up_proj.weight", [INTER, HIDDEN]
        yield p + "mlp.down_proj.weight", [HIDDEN, INTER]
    yield "language_model.model.norm.weight", [HIDDEN]


def write(out):
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(3)
    header, blobs, at = {}, [], 0
    for name, shape in tensors():
        n = shape[0] * (shape[1] if len(shape) > 1 else 1)
        # uniform: random() alone is bit-identical everywhere (gauss() goes through libm)
        data = array.array("f", [rng.random() - 0.5 for _ in range(n)])
        if sys.byteorder == "big":
            data.byteswap()
        blob = data.tobytes()
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[at, at + len(blob)])
        at += len(blob)
        blobs.append(blob)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with open(out / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + b"".join(blobs))
    (out / "config.json").write_text(json.dumps(config(), indent=1) + "\n", encoding="utf-8")
    symbols = byte_symbols()
    added = [dict(id=256 + i, content=s, special=True, normalized=False, single_word=False,
                  lstrip=False, rstrip=False) for i, s in enumerate(SPECIALS)]
    byte_level = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=True)
    tok = dict(version="1.0", truncation=None, padding=None, added_tokens=added, normalizer=None,
               pre_tokenizer=byte_level, post_processor=None, decoder=byte_level,
               model=dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="",
                          end_of_word_suffix="", fuse_unk=False, byte_fallback=False,
                          ignore_merges=True, vocab={symbols[i]: i for i in range(256)}, merges=[]))
    (out / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False) + "\n", encoding="utf-8")


def reference(model_dir, path):
    import torch
    from transformers import Mistral3Config, Mistral3ForConditionalGeneration, PixtralVisionConfig
    from safetensors.torch import load_file

    cfg = config()
    text = dict(cfg["text_config"])
    vision = PixtralVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                 num_attention_heads=2, head_dim=16, image_size=28, patch_size=14)
    model = Mistral3ForConditionalGeneration(Mistral3Config(
        text_config=text, vision_config=vision, image_token_index=300, tie_word_embeddings=True))
    state = load_file(model_dir / "model.safetensors")
    lm = model.model.language_model
    missing, unexpected = lm.load_state_dict(
        {k.removeprefix("language_model.model."): v for k, v in state.items()}, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    model.tie_weights()
    model.eval()
    ids = torch.tensor([PROMPT])
    with torch.no_grad():
        last = model(input_ids=ids).logits[0, -1]
        out = model.generate(ids, max_new_tokens=16, do_sample=False, pad_token_id=0,
                             eos_token_id=None)[0, len(PROMPT):].tolist()
    top = torch.topk(last, 8).indices.tolist()
    ref = dict(generator="tools/make_ministral_tiny.py", prompt=PROMPT, greedy=out,
               top_logits={str(i): round(float(last[i]), 5) for i in top})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ref) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("ministral_tiny_model"))
    ap.add_argument("--reference", type=Path, help="also write the transformers answers (needs torch)")
    args = ap.parse_args()
    write(args.output)
    if args.reference:
        reference(args.output, args.reference)


if __name__ == "__main__":
    main()
