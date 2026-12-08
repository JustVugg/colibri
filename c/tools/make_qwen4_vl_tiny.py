#!/usr/bin/env python3
"""Tiny Qwen4-35B-A3B-shaped vision-language fixture and its token-exact reference.

Qwen4MoeForConditionalGeneration at toy widths: the qwen38 engine's text model (the
geometry of make_qwen38_tiny.py, Qwen4-MoE's text classes) plus a small tower of the
family's ViT. One prompt holds ONE image; ref.json records the prompt ids, the greedy
ids and the image patches, so `SNAP=<dir> ./qwen38 <cap> 8 <dir>/ref.json` is held to
transformers' tokens. A random model answers anything; token equality is the test.

The image grid is 4 x 8 patches: 2 x 4 tokens after the merge, so the text after the
picture resumes at start + max(2, 4) = start + 4 while 8 positions went by, and every
position after it (the QSA indexer's pooled keys included) depends on the interleaved
M-RoPE positions. The reference is also generated with 1D positions; the fixture is
refused unless the two differ, so a 1D engine cannot pass ref.json (the negative
control). --mmproj writes the tower as llama.cpp's mmproj too (tools/qwen_vision_mmproj.py)
and a copy of the checkpoint without it, for Q38_MMPROJ.

The QSA indexer keeps the best indexer_budget / compress_ratio blocks; torch's topk
leaves the order of equal scores undefined, so the reference ranks ties as the engine
does (higher score first, then the lower block: a stable descending sort), and says
whether the plain topk agreed.

  python3 tools/make_qwen4_vl_tiny.py --out qwen4_vl_tiny [--mmproj]
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

SEED = 20261205
VOCAB = 64
IMAGE, VIDEO, START, END = 60, 61, 62, 63   # special ids inside the toy vocabulary


def _config(grid_merge=2):
    from transformers import Qwen4MoeConfig
    text = dict(
        vocab_size=VOCAB, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, max_position_embeddings=128, hidden_act="silu",
        rms_norm_eps=1e-6,
        # the release's rope: interleaved M-RoPE over a part of head_dim. A rotary width of
        # 16 gives eight frequencies: [5, 1, 2] puts frequency 1 on h, 2 and 5 on w, and
        # leaves frequency 4 (an h slot by i % 3, past 3 * 1) on t. theta 50 keeps the h and
        # w angles big enough that swapping the two axes changes the tokens (9/16 with them
        # swapped), not only the last digits. The section bound itself moves a row of 2 x 4
        # by too little to change a token here; the real [11, 11, 10] never reaches it (its
        # three sections cover all 32 frequencies)
        rope_parameters={"rope_type": "default", "rope_theta": 50.0, "partial_rotary_factor": 0.5,
                         "mrope_interleaved": True, "mrope_section": [5, 1, 2]},
        layer_types=["linear_attention", "indexed_attention", "linear_attention", "indexed_attention"],
        linear_conv_kernel_dim=4, linear_key_head_dim=4, linear_value_head_dim=4,
        linear_num_key_heads=2, linear_num_value_heads=4,
        hc_count=4, hc_lowrank=8, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=4, split_ngram_parts=2, ple_layer_ids=[1],
        ple_embed_dim=32, ple_conv_kernel_size=4,
        # the indexer's head holds the rotary width (transformers requires it); a budget of 4
        # tokens in blocks of 2 out of the ~30 positions makes the selection matter
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=4,
        indexer_compress_ratio=2,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8, shared_expert_intermediate_size=8,
        norm_topk_prob=True, output_gate_type="sigmoid", attention_bias=False, attention_dropout=0.0,
        tie_word_embeddings=False, use_cache=True, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    vision = dict(depth=2, hidden_size=32, num_heads=4, intermediate_size=64, patch_size=16,
                  spatial_merge_size=grid_merge, temporal_patch_size=2, in_channels=3,
                  out_hidden_size=32, num_position_embeddings=64,
                  hidden_act="gelu_pytorch_tanh", deepstack_visual_indexes=[])
    return Qwen4MoeConfig(text_config=text, vision_config=vision, image_token_id=IMAGE,
                          video_token_id=VIDEO, vision_start_token_id=START, vision_end_token_id=END,
                          tie_word_embeddings=False)


SPECIALS = {"<|image_pad|>": IMAGE, "<|video_pad|>": VIDEO, "<|vision_start|>": START, "<|vision_end|>": END}


def write_tokenizer(out: Path):
    """One token per byte for ids 0..59 (the GPT-2 byte map tok.h builds) plus Qwen's vision
    specials at their fixture ids: a directory without vision_config finds its image
    placeholder by its piece, <|image_pad|>, as an imported GGUF's would."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
    from prefix_serve_harness import byte_level_vocab
    vocab = {k: v for k, v in byte_level_vocab(256).items() if v < IMAGE}
    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": False, "special": True} for t, i in sorted(SPECIALS.items(), key=lambda kv: kv[1])]
    (out / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "added_tokens": added,
        "model": {"type": "BPE", "vocab": vocab, "merges": []}}), encoding="utf-8")


def _greedy(model, prompt, patches, grid_h, grid_w, max_new):
    """Fixed-length greedy decode (an EOS does not stop it: the engine's reference run is
    fixed-length too)."""
    input_ids = torch.tensor([prompt])
    kwargs = dict(pixel_values=patches, image_grid_thw=torch.tensor([[1, grid_h, grid_w]]),
                  mm_token_type_ids=(input_ids == IMAGE).int())
    out, cache, current, last = list(prompt), None, input_ids, None
    model.model.rope_deltas = None
    with torch.no_grad():
        for step in range(max_new):
            res = model(input_ids=current, cache=cache, use_cache=True, **(kwargs if step == 0 else {}))
            last = res.logits[0, -1]
            token = int(last.argmax())
            out.append(token)
            cache, current = res.cache if hasattr(res, "cache") else res.past_key_values, torch.tensor([[token]])
    _greedy.last_logits = [float(v) for v in last]   # the row the last token was picked from
    return out


def _engine_topk(module):
    """Rank equal indexer scores as the engine does (stable descending sort)."""
    original = module.select_topk_indices

    def ranked(scores, budget, deterministic=False):
        return original(scores, budget, deterministic=True)
    module.select_topk_indices = ranked
    return original


def build(out: Path, grid_h=4, grid_w=8, max_new=16, seed=SEED, mmproj=False):
    from safetensors.torch import load_file, save_file
    from transformers import Qwen4MoeForConditionalGeneration
    from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

    config = _config()
    torch.manual_seed(seed)
    model = Qwen4MoeForConditionalGeneration(config).eval()
    gen = torch.Generator().manual_seed(seed + 7)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "visual" in name:              # a tower whose output is not noise-small
                parameter.copy_(torch.randn(parameter.shape, generator=gen) * 0.5)
            elif parameter.ndim == 1 or name.endswith(("A_log", "dt_bias")):
                parameter.add_(0.2 * torch.randn(parameter.shape, generator=gen))   # no constant vector
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    # the release's config.json names the QSA layers full_attention (the engine reads both)
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    tc["layer_types"] = ["full_attention" if t == "indexed_attention" else t for t in tc["layer_types"]]
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    write_tokenizer(out)

    tokens = (grid_h // 2) * (grid_w // 2)
    prompt = [1, 3, 4, START] + [IMAGE] * tokens + [END, 5, 6, 7, 8]
    features = 3 * 2 * 16 * 16
    patches = torch.randn(grid_h * grid_w, features, generator=torch.Generator().manual_seed(seed + 1))

    plain = _greedy(model, prompt, patches, grid_h, grid_w, max_new)
    original = _engine_topk(modeling)
    try:
        full = _greedy(model, prompt, patches, grid_h, grid_w, max_new)
        final_logits = _greedy.last_logits
        # the negative control: the same model with 1D positions (every axis the token's index)
        rope_index = model.model.get_rope_index

        def one_d(input_ids, *args, **kwargs):
            n = input_ids.shape[1]
            return torch.arange(n).view(1, 1, n).expand(3, input_ids.shape[0], n).clone(), torch.zeros(
                (input_ids.shape[0], 1), dtype=torch.long)
        model.model.get_rope_index = one_d
        try:
            one_d_ids = _greedy(model, prompt, patches, grid_h, grid_w, max_new)
        finally:
            model.model.get_rope_index = rope_index
    finally:
        modeling.select_topk_indices = original
    gen_3d, gen_1d = full[len(prompt):], one_d_ids[len(prompt):]
    same_1d = sum(a == b for a, b in zip(gen_3d, gen_1d))
    if gen_3d == gen_1d:
        sys.exit("the 1D-position reference equals the M-RoPE one: this fixture could not tell them apart")
    reference = {"schema_version": 2, "prompt_ids": prompt, "full_ids": full, "mode": "full", "model": "qwen4_vl_tiny",
                 "seed": seed, "reference_dtype": "float32", "final_logits": final_logits,
                 "topk_ties_as_engine": True, "plain_topk_agrees": plain == full,
                 "one_d_positions": {"full_ids": one_d_ids, "matching": same_1d, "of": len(gen_3d)},
                 "image": {"grid_h": grid_h, "grid_w": grid_w,
                           "patches": [round(float(v), 7) for v in patches.reshape(-1)]}}
    (out / "ref.json").write_text(json.dumps(reference), encoding="utf-8")
    print(f"wrote {out}: {tokens} image tokens, prompt {len(prompt)}, generated {gen_3d}")
    print(f"  1D positions give {gen_1d} ({same_1d}/{len(gen_3d)} the same); plain topk "
          f"{'agrees' if plain == full else 'differs on a tie'}")

    if mmproj:   # the tower as llama.cpp's mmproj, and the checkpoint without it (Q38_MMPROJ)
        here = Path(__file__).resolve().parent
        subprocess.run([sys.executable, str(here / "qwen_vision_mmproj.py"), "--model", str(out),
                        "--out", str(out / "mmproj-tiny-F32.gguf")], check=True)
        nv = out.parent / (out.name + "_nv")
        shutil.rmtree(nv, ignore_errors=True)
        nv.mkdir()
        for f in out.iterdir():
            if f.suffix == ".safetensors":
                kept = {k: v for k, v in load_file(str(f)).items() if ".visual." not in k}
                save_file(kept, str(nv / f.name), metadata={"format": "pt"})
            elif f.is_file() and not f.name.startswith("mmproj"):
                shutil.copy2(f, nv / f.name)
        index = nv / "model.safetensors.index.json"
        if index.exists():
            idx = json.loads(index.read_text())
            idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if ".visual." not in k}
            index.write_text(json.dumps(idx))
        nv_cfg = json.loads((nv / "config.json").read_text())   # a text-only directory: the mmproj names the tower
        for key in ("vision_config", "image_token_id"):
            nv_cfg.pop(key, None)
        (nv / "config.json").write_text(json.dumps(nv_cfg, indent=2) + "\n")
        print(f"  {out / 'mmproj-tiny-F32.gguf'} and {nv} (no tower, no vision_config)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--mmproj", action="store_true",
                        help="also the tower as an mmproj GGUF and a copy of the model without it")
    args = parser.parse_args()
    build(args.out, max_new=args.max_new, seed=args.seed, mmproj=args.mmproj)
    return 0


if __name__ == "__main__":
    sys.exit(main())
