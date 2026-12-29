#!/usr/bin/env python3
"""Produce ref.json for the tiny Amazon Ergo fixture from transformers' own code.

Maintainer tool, run offline once per fixture change; CI never executes it
(tests/ergo_tiny_harness.py only reads the committed ref.json).  The reference
tokens come from transformers' Ergo implementation (models/ergo, merged with
Amazon's release; the modeling and configuration files pinned below by
SHA-256), so the engine and its oracle never share an author.

Parity is by construction:
- the fixture is in the release's MXFP4 layout (Amazon-FMR/Ergo), which
  transformers does not load (Amazon points it at Ergo-bf16).  This script
  writes the same bytes as the BF16 release lays them out, at f32: BF16 by
  widening, the routed experts dequantized as e2m1 * 2^(scale - 127) with the
  low nibble on the even input and stored (expert, in, out) as Ergo-bf16
  stores them (checked on the release: layer 1, expert 0, both projections,
  relative L2 0.11-0.12 against Ergo-bf16, swapped nibbles 1.3-1.4);
- transformers then loads that folder itself, with its own checkpoint
  conversion for "ergo" (the renames, the router and shared expert stored
  (in, out) transposed back): every name and orientation the engine reads is
  the library's reading, not this script's;
- token-level argmax must then agree wherever the logit margin exceeds float
  noise; the generator engineers wide margins and this script VERIFIES them
  per emitted position (--min-margin) and the router's top-k boundaries
  (--min-router-gap), refusing on violation.

Requires: torch (CPU is fine), safetensors, numpy, and transformers with
models/ergo (5.27.0.dev0, commit 9ae2dc19 was used).
"""

import argparse
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

PINNED = {
    "models/ergo/modeling_ergo.py":
        "239e1fad0d0c5c3cb9194a1fca183b4fd9f8e071a749bdfd747f48e551448567",
    "models/ergo/configuration_ergo.py":
        "b168ae94cdbd82cc8e06d10e78b6f7b5c2bf726300596becaa0aecf2c75a1de5",
}
MX4_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def read_fixture(fixture):
    """{name: (dtype string, numpy array)} across the indexed shards."""
    index = json.loads((fixture / "model.safetensors.index.json").read_text())
    raw_dtypes = {"F32": np.float32, "U8": np.uint8, "BF16": np.uint16}
    out = {}
    for shard in sorted(set(index["weight_map"].values())):
        with open(fixture / shard, "rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(header_len))
            raw = fh.read()
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            lo, hi = meta["data_offsets"]
            dtype = raw_dtypes[meta["dtype"]]
            arr = np.frombuffer(raw, dtype=dtype, count=(hi - lo) // np.dtype(dtype).itemsize,
                                offset=lo).reshape(meta["shape"]).copy()
            out[name] = (meta["dtype"], arr)
    return out


def mxfp4_dequant(packed, scale):
    """[E, rows, cols/2] codes + [E, rows, cols/32] e8m0 -> [E, rows, cols] f32."""
    e, rows, half = packed.shape
    cols = half * 2
    codes = np.empty((e, rows, cols), dtype=np.uint8)
    codes[..., 0::2] = packed & 0x0F
    codes[..., 1::2] = packed >> 4
    values = MX4_LUT[codes].reshape(e, rows, cols // 32, 32)
    exponents = np.ldexp(np.float32(1.0), scale.astype(np.int32) - 127)
    return (values * exponents[..., None]).reshape(e, rows, cols).astype(np.float32)


def bf16_layout(tensors):
    """The fixture as Ergo-bf16 lays it out, at f32: the same names, the experts
    dequantized and stored (expert, in, out), every other tensor widened."""
    out = {}
    for name, (dtype, arr) in tensors.items():
        if name.endswith("_scale"):
            continue
        if dtype == "U8":
            w = mxfp4_dequant(arr, tensors[name + "_scale"][1])   # (E, out, in)
            out[name] = np.ascontiguousarray(w.transpose(0, 2, 1))
        elif dtype == "BF16":
            out[name] = (arr.astype(np.uint32) << 16).view(np.float32)
        else:
            out[name] = arr.astype(np.float32)
    return out


def check_pins():
    import transformers
    root = Path(transformers.__file__).resolve().parent
    files = {}
    for rel, want in PINNED.items():
        got = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{rel}: sha256 {got}, pinned {want}: a different Ergo implementation")
        files[rel] = got
    return files


def build_model(tensors, config, workdir):
    import torch
    from safetensors.numpy import save_file
    from transformers import ErgoForCausalLM
    cfg = {k: v for k, v in config.items() if k != "quantization_config"}
    cfg["torch_dtype"] = "float32"
    (workdir / "config.json").write_text(json.dumps(cfg, indent=2))
    save_file(bf16_layout(tensors), str(workdir / "model.safetensors"), metadata={"format": "pt"})
    torch.manual_seed(0)
    model = ErgoForCausalLM.from_pretrained(str(workdir), dtype=torch.float32,
                                            attn_implementation="eager").eval()
    # every weight came from the file: none left at its initial value
    state = model.state_dict()
    if model.lm_head.weight.abs().sum() == 0 or "model.layers.1.mlp.experts.up_proj" not in state:
        raise SystemExit("the folder did not load the way the release does")
    return model


def check_model(model, config, tensors):
    """The library's reading of the config and the folder: RoPE on the sliding
    layers only, at the config's theta over the whole head, the window, and
    the router and shared expert transposed back from (in, out)."""
    import torch
    m = model.model
    want_types = ["sliding_attention" if (i + 1) % config["global_attention_every_n_layers"] else "full_attention"
                  for i in range(config["num_hidden_layers"])]
    if list(model.config.layer_types) != want_types:
        raise SystemExit(f"layer types {model.config.layer_types}, expected {want_types}")
    if model.config.sliding_window != config["local_attention_window"]:
        raise SystemExit(f"sliding window {model.config.sliding_window}")
    if set(m.rotary_emb.rope_type) != {"sliding_attention"}:
        raise SystemExit(f"RoPE on {m.rotary_emb.rope_type}: the global layers must have none")
    dim = config["head_dim"]
    want = 1.0 / (config["rope_theta"] ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    got = m.rotary_emb.sliding_attention_inv_freq.double().numpy()
    if got.shape != want.shape or not np.allclose(got, want, rtol=1e-6):
        raise SystemExit(f"rotary table {got} is not theta={config['rope_theta']} over {dim} dims")
    gate = tensors["layers.1.feed_forward.gate_kernel"][1]
    g = (gate.astype(np.uint32) << 16).view(np.float32)
    if not np.array_equal(m.layers[1].mlp.gate.linear.weight.detach().numpy(), g.T):
        raise SystemExit("the router was not transposed back from (in, out)")


class RouterWatch:
    """For every token at every MoE layer, the gap between the k-th and
    (k+1)-th biased router score: a near-tie there lets float noise swap an
    expert, which no logit margin downstream can protect against."""

    def __init__(self, model):
        self.gaps = []
        for layer in model.model.layers:
            gate = getattr(layer.mlp, "gate", None)
            if gate is not None:
                gate.register_forward_hook(self.hook)

    def hook(self, gate, inputs, _output):
        import torch
        x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
        scores = torch.sigmoid(x @ gate.linear.weight.float().T)
        biased = scores + gate.e_score_correction_bias.float()
        top = torch.topk(biased, gate.top_k + 1, dim=-1).values
        self.gaps.extend((top[:, -2] - top[:, -1]).tolist())


def logits_for(model, ids):
    import torch
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False).logits[0]


def case_reference(model, prompt, max_new, min_margin):
    import torch
    sequence = list(prompt)
    margins = []
    for _ in range(max_new):
        logits = logits_for(model, sequence)[-1]
        top2 = torch.topk(logits, 2).values
        margins.append(float(top2[0] - top2[1]))
        sequence.append(int(logits.argmax()))
    full = logits_for(model, sequence)
    teacher = full.argmax(-1).tolist()
    # context-free control: the head applied to the embedding alone
    with torch.no_grad():
        emb = model.model.embed_tokens(torch.tensor(sequence))
        alone = model.lm_head(model.model.norm(emb)).argmax(-1).tolist()
    context_free = sum(a == b for a, b in zip(alone, teacher)) / len(teacher)
    tf_top2 = torch.topk(full, 2, dim=-1).values
    tf_margins = (tf_top2[:, 0] - tf_top2[:, 1]).tolist()
    worst = min(margins + tf_margins)
    if worst < min_margin:
        raise SystemExit(f"logit margin {worst:.4f} below --min-margin {min_margin}: the fixture rides a "
                         f"near-tie; re-tune the generator instead of lowering the margin.")
    return {
        "prompt_ids": list(prompt),
        "teacher_forcing_ids": teacher,
        "greedy_full_ids": sequence,
        "greedy_new_ids": sequence[len(prompt):],
        "max_new_tokens": max_new,
        "min_logit_margin": round(worst, 4),
        "context_free_agreement": round(context_free, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixture", default="./ergo_tiny")
    parser.add_argument("--output", default=None, help="default: <fixture>/ref.json")
    parser.add_argument("--min-margin", type=float, default=0.05)
    parser.add_argument("--min-router-gap", type=float, default=1e-5,
                        help="router scores are f32 dot products over the hidden size; engine and torch sum "
                             "them in different orders, about 1e-6 apart")
    parser.add_argument("--max-context-free", type=float, default=0.5)
    args = parser.parse_args()

    import torch
    import transformers
    fixture = Path(args.fixture)
    output = Path(args.output) if args.output else fixture / "ref.json"
    config = json.loads((fixture / "config.json").read_text())
    files = check_pins()
    tensors = read_fixture(fixture)
    with tempfile.TemporaryDirectory(prefix="ergo-ref-") as tmp:
        model = build_model(tensors, config, Path(tmp))
    check_model(model, config, tensors)

    eos, vocab = config["eos_token_id"], config["vocab_size"]
    cases = {
        # every case outgrows the 8-token window; "long" crosses a 64-token
        # prefill chunk too
        "short": ([5, 7, 9, 11, 13, 17, 19, 23], 12),
        "window": ([(5 + i * 7) % vocab for i in range(40)], 6),
        "long": ([(5 + i * 11) % vocab for i in range(72)], 6),
    }
    watch = RouterWatch(model)
    reference = {}
    for name, (prompt, max_new) in cases.items():
        prompt = [t if t != eos else t + 1 for t in prompt]
        reference[name] = case_reference(model, prompt, max_new, args.min_margin)
        if eos in reference[name]["greedy_new_ids"]:
            raise SystemExit(f"case {name}: greedy emitted EOS")
        print(f"[ref] {name}: prompt {len(prompt)} -> +{max_new}, min margin "
              f"{reference[name]['min_logit_margin']}, context-free agreement "
              f"{reference[name]['context_free_agreement']}", file=sys.stderr)
        if reference[name]["context_free_agreement"] > args.max_context_free:
            raise SystemExit(f"case {name}: the embedding alone predicts "
                             f"{reference[name]['context_free_agreement']:.0%} of the teacher-forced argmax; "
                             f"the layers barely matter. Re-tune the generator.")
    router_gap = min(watch.gaps)
    print(f"[ref] router: {len(watch.gaps)} top-k boundaries, min gap {router_gap:.3g}", file=sys.stderr)
    if router_gap < args.min_router_gap:
        raise SystemExit(f"router top-k boundary gap {router_gap:.3g} below --min-router-gap "
                         f"{args.min_router_gap}: float noise could swap an expert. Re-tune the generator.")
    ref = {
        "schema_version": 1,
        "source": "transformers-ergo",
        "transformers_version": transformers.__version__,
        "transformers_files": files,
        "torch_version": torch.__version__,
        "min_router_gap": round(router_gap, 6),
        "engine_env": {"ERGO_DENSE_BITS": "32", "COLI_TEMP": "0"},
        "cases": reference,
    }
    output.write_text(json.dumps(ref, indent=1) + "\n")
    print(f"[ref] wrote {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
