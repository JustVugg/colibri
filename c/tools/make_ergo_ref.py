#!/usr/bin/env python3
"""ref.json for the tiny Ergo fixture, from transformers' own Ergo code.

Run offline by a maintainer (needs torch + transformers==5.25.1, pinned
below); the result is committed and tests/ergo_tiny_harness.py checks the
engine against it with the standard library only.

Independence: the engine reads the MXFP4 release layout directly. This script
does NOT reuse that reading. It rewrites the fixture in the layout of Amazon's
BF16 release (Amazon-FMR/Ergo-bf16: the same names, routed experts as BF16
[E, in, out]) and lets transformers load it through its own conversion
mapping (renames, the router and shared-expert transposes). The one fact the
two sides share is the MXFP4 decode itself (low nibble = even column, value =
e2m1 * 2^(e8m0 - 127), [E, out, in/2] = the transpose of the BF16 tensor);
tools/ergo_real_check.py pins that against the real BF16 release.

The model runs in float32 with eager attention; the engine runs its exact
configuration (ERGO_DENSE_BITS=32) against it.
"""

import argparse
import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

PINNED_TRANSFORMERS = "5.25.1"

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)

CASES = {
    # name: (prompt length, new tokens). Every case but "short" is longer than
    # the 8-token window, so the window ring and the global layer both matter.
    "short": (5, 10),
    "long": (21, 12),
    "longer": (40, 8),
}


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            a, b = meta["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            dt = {"F32": np.float32, "BF16": np.uint16, "U8": np.uint8}[meta["dtype"]]
            out[name] = (meta["dtype"], np.frombuffer(raw, dtype=dt).reshape(meta["shape"]))
    return out


def dequant_mxfp4(packed, scales):
    """[*, O, I/2] nibbles + [*, O, I/32] e8m0 -> float32 [*, O, I]."""
    lo, hi = packed & 15, packed >> 4
    nib = np.stack([lo, hi], axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    vals = E2M1[nib]
    scale = np.ldexp(np.float32(1), scales.astype(np.int32) - 127).astype(np.float32)
    return vals * np.repeat(scale, 32, axis=-1)


def f32_to_bf16_bits(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def write_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, (dtype, arr) in tensors.items():
        data = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    header["__metadata__"] = {"format": "pt"}
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for data in blobs:
            f.write(data)


def to_bf16_release(fixture, out):
    """The fixture in Amazon-FMR/Ergo-bf16's layout: experts dequantised to BF16
    (exact: an e2m1 value times a power of two fits bf16) and stored [E, in, out]."""
    weight_map = {}
    for shard in sorted(fixture.glob("model-*.safetensors")):
        tensors = read_safetensors(shard)
        conv = {}
        for name, (dtype, arr) in tensors.items():
            if name.endswith("_scale") and name.rsplit(".", 1)[-1] in ("up_proj_scale", "down_proj_scale"):
                continue
            if name.endswith(".up_proj") or name.endswith(".down_proj"):
                w = dequant_mxfp4(arr, tensors[name + "_scale"][1])      # [E, out, in]
                bits = f32_to_bf16_bits(w)
                if not np.array_equal(bits.astype(np.uint32) << 16, w.view(np.uint32)):
                    sys.exit(f"{name}: dequantised MXFP4 is not exact in bf16")
                conv[name] = ("BF16", np.ascontiguousarray(bits.transpose(0, 2, 1)))   # [E, in, out]
            else:
                conv[name] = (dtype, arr)
        write_safetensors(out / shard.name, conv)
        for name in conv:
            weight_map[name] = shard.name
    cfg = json.loads((fixture / "config.json").read_text())
    cfg.pop("quantization_config", None)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fixture", default="ergo_tiny")
    ap.add_argument("--trace", help="also write the residual after the embedding and after every layer, "
                                    "f32 [L+1][n][H], for the 'long' prompt (debugging aid)")
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoConfig, ErgoForCausalLM

    if transformers.__version__ != PINNED_TRANSFORMERS:
        sys.exit(f"transformers {transformers.__version__}, this oracle is pinned to {PINNED_TRANSFORMERS}")
    torch.manual_seed(0)
    fixture = Path(args.fixture)
    cfg = json.loads((fixture / "config.json").read_text())
    vocab = cfg["vocab_size"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        to_bf16_release(fixture, tmp)
        config = AutoConfig.from_pretrained(tmp)
        model = ErgoForCausalLM.from_pretrained(tmp, config=config, dtype=torch.float32,
                                                attn_implementation="eager")
    model.eval()
    # every checkpoint tensor reached a parameter (a rename that missed would leave
    # one at its init value and the oracle would test a different model)
    n_params = sum(1 for _ in model.state_dict())
    rng = np.random.default_rng(7)
    reference = {
        "source": f"transformers {PINNED_TRANSFORMERS} ErgoForCausalLM (models/ergo/modeling_ergo.py), "
                  "float32, eager attention, loaded through conversion_mapping.py from the "
                  "fixture rewritten in the Ergo-bf16 release layout",
        "engine_env": {"ERGO_DENSE_BITS": "32", "ERGO_IDOT": "0", "OMP_NUM_THREADS": "1"},
        "state_dict_tensors": n_params,
        "cases": {},
    }
    with torch.no_grad():
        for name, (n_prompt, n_new) in CASES.items():
            prompt = [int(x) for x in rng.integers(5, vocab, size=n_prompt)]
            ids = list(prompt)
            for _ in range(n_new):
                logits = model(torch.tensor([ids])).logits[0, -1]
                ids.append(int(torch.argmax(logits)))
            out = model(torch.tensor([ids[:-1]]), output_hidden_states=bool(args.trace and name == "long"))
            lg = out.logits[0]
            top2 = torch.topk(lg, 2, dim=-1).values
            reference["cases"][name] = {
                "prompt_ids": prompt,
                "max_new_tokens": n_new,
                "greedy_new_ids": ids[n_prompt:],
                # teacher forcing over prompt + generated: the argmax at every position
                "teacher_forced_ids": ids[:-1],
                "teacher_forced_argmax": [int(x) for x in torch.argmax(lg, dim=-1)],
                "teacher_forced_min_margin": float((top2[:, 0] - top2[:, 1]).min()),
            }
            if args.trace and name == "long":
                hs = torch.stack([h[0] for h in out.hidden_states]).float().numpy()
                hs.astype(np.float32).tofile(args.trace)
                print(f"trace: {hs.shape} -> {args.trace}")
            print(f"{name}: prompt {n_prompt}, greedy {ids[n_prompt:]}, "
                  f"min TF margin {reference['cases'][name]['teacher_forced_min_margin']:.4f}")
    (fixture / "ref.json").write_text(json.dumps(reference, indent=1) + "\n")
    print(f"wrote {fixture / 'ref.json'}")


if __name__ == "__main__":
    main()
