#!/usr/bin/env python3
"""Compare c/ministral with transformers on tiny random Ministral 3 models.

    make ministral && python3 tools/check_ministral.py

Needs torch and transformers. No download. YaRN's original length is 16 positions, so a
90-token prompt exercises both the rescaled frequencies and the query temperature.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import (Ministral3Config, Ministral3ForCausalLM, Mistral3Config,
                          Mistral3ForConditionalGeneration, PixtralVisionConfig)

ENGINE = str(Path(__file__).resolve().parent.parent / "ministral")


def build(path, tie, wrapped, dtype, mscale_all):
    torch.manual_seed(len(path.name))
    text = Ministral3Config(
        vocab_size=512, hidden_size=96, intermediate_size=160, num_hidden_layers=3,
        num_attention_heads=8, num_key_value_heads=2, head_dim=32, tie_word_embeddings=tie,
        max_position_embeddings=4096, bos_token_id=1, eos_token_id=2,
        rope_parameters=dict(rope_type="yarn", rope_theta=1e6, factor=16.0,
                             original_max_position_embeddings=16, beta_fast=4.0, beta_slow=1.0,
                             mscale=1.0, mscale_all_dim=mscale_all, llama_4_scaling_beta=0.5))
    if wrapped:   # the released layout: a vision tower beside text_config
        vision = PixtralVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                     num_attention_heads=2, head_dim=16, image_size=28, patch_size=14)
        model = Mistral3ForConditionalGeneration(Mistral3Config(
            text_config=text, vision_config=vision, image_token_index=10, tie_word_embeddings=tie))
    else:
        model = Ministral3ForCausalLM(text)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.3)
    if tie:
        model.tie_weights()
    model.to(dtype).save_pretrained(path)
    # reload: converting in place would also round the rotary frequencies
    return type(model).from_pretrained(path, dtype=torch.float32).eval()


def check(name, root, tie, wrapped, dtype, mscale_all):
    path = root / name
    model = build(path, tie, wrapped, dtype, mscale_all)
    ids = torch.randint(3, 512, (1, 90))
    with torch.no_grad():
        ref = model(input_ids=ids).logits[0].numpy()
        gen = model.generate(ids, max_new_tokens=24, do_sample=False, pad_token_id=0,
                             eos_token_id=None)[0, 90:].tolist()
    args = [ENGINE, str(path), "--ids", " ".join(map(str, ids[0].tolist()))]
    worst = 0.0
    for chunk in (90, 7, 1):
        dump = root / "logits.bin"
        subprocess.run(args + ["--dump-logits", str(dump), "--chunk", str(chunk)],
                       check=True, capture_output=True)
        got = np.fromfile(dump, dtype=np.float32).reshape(ref.shape)
        worst = max(worst, float(np.abs(got - ref).max()))
    run = subprocess.run(args + ["-n", "24", "--print-ids"], check=True, capture_output=True, text=True)
    out = [int(x) for x in run.stdout.split()]
    want = gen[:gen.index(2)] if 2 in gen else gen
    ok = worst < 2e-3 and out == want
    print(f"{'PASS' if ok else 'FAIL'} {name}: max logit difference {worst:.1e}, "
          f"greedy {sum(a == b for a, b in zip(out, want))}/{len(want)}")
    return ok


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        results = [check("plain_f32", root, False, False, torch.float32, 1.0),
                   check("wrapped_tied_bf16", root, True, True, torch.bfloat16, 1.0),
                   check("f16_mscale0", root, False, False, torch.float16, 0.0)]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
