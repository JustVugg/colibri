#!/usr/bin/env python3
"""Create a deterministic, text-only Qwen4-Exp-shaped Qwen3.8 fixture.

The fixture deliberately uses :class:`Qwen4ExpForCausalLM` (the upstream text
class), rather than the multimodal ``Qwen4ExpForConditionalGeneration``
wrapper.  Consequently its state-dict names start at ``model.embed_tokens``;
the released multimodal checkpoint adds the extra ``model.language_model``
prefix.  This keeps vision and MTP weights out while retaining the exact text
module names (``layers.*.linear_attn``, ``layers.*.self_attn``, ``layers.*.ple``
and ``layers.*.mlp``) an engine needs to support.  ``--mtp`` adds an MTP head
under the release's ``mtp.*`` names (transformers has none; see _add_mtp).

Usage::

    python tools/make_qwen38_tiny.py --out ./qwen38_tiny

Requires Transformers >= 5.16.1, the first release with Qwen4-Exp support.
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from pathlib import Path

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass

try:
    import torch
except ImportError as exc:
    sys.exit(f"Missing dependency: {exc}. Install torch and transformers.")


TRANSFORMERS_VERSION = "5.16.1"
SEED = 20260826


def _classes():
    try:
        import transformers
        from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
    except ImportError as exc:
        sys.exit(
            f"Missing Qwen4-Exp support. Install transformers>={TRANSFORMERS_VERSION}: {exc}"
        )
    from packaging.version import Version
    if Version(transformers.__version__) < Version(TRANSFORMERS_VERSION):
        sys.exit(
            f"Qwen3.8 fixture generation requires transformers>={TRANSFORMERS_VERSION}; "
            f"found {transformers.__version__}."
        )
    if transformers.__version__ != TRANSFORMERS_VERSION:
        # weights and ref.json come from the same run, so the engine gate still holds
        print(f"note: transformers {transformers.__version__} (fixtures were made with "
              f"{TRANSFORMERS_VERSION})", file=sys.stderr)
    return transformers, Qwen4ExpForCausalLM, Qwen4ExpTextConfig


def _digest(tensor):
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def _reference(model, prompt_ids, max_new):
    model.eval()
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        prefill = model(
            input_ids=input_ids,
            use_cache=True,
            output_hidden_states=True,
            output_router_logits=True,
        )
        next_id = prefill.logits[:, -1:, :].argmax(dim=-1)
        decode = model(
            input_ids=next_id,
            past_key_values=prefill.past_key_values,
            use_cache=True,
            output_hidden_states=True,
            output_router_logits=True,
        )
        # Fixed-length greedy decode is intentional.  The seeded fixture emits
        # EOS before max_new, and continuing through it exercises the PLE
        # history reset that an ordinary generate() call would stop before.
        generated = input_ids
        current = input_ids
        past = None
        for _ in range(max_new):
            step = model(input_ids=current, past_key_values=past, use_cache=True)
            token = step.logits[:, -1:, :].argmax(dim=-1)
            generated = torch.cat((generated, token), dim=1)
            current = token
            past = step.past_key_values

    def summary(outputs):
        logits = outputs.logits
        hidden = outputs.hidden_states[-1] if outputs.hidden_states else None
        return {
            "logits_shape": list(logits.shape),
            "logits_sha256": _digest(logits),
            "last_logits_argmax": int(logits[:, -1, :].argmax(dim=-1).item()),
            "last_hidden_shape": list(hidden.shape) if hidden is not None else None,
            "last_hidden_sha256": _digest(hidden) if hidden is not None else None,
            "router_layers": len(outputs.router_logits) if outputs.router_logits else 0,
        }

    full_ids = generated[0].tolist()
    return {
        "prefill": summary(prefill),
        "decode": {"input_ids": next_id[0].tolist(), **summary(decode)},
        "prompt_ids": prompt_ids,
        "full_ids": full_ids,
        "generated_ids": full_ids[len(prompt_ids) :],
        # Token equality is necessary but not sufficient: retain the logits
        # that predicted the final generated ID for a numeric C-engine gate.
        "final_logits": step.logits[0, -1, :].float().cpu().tolist(),
        "cache_class": type(prefill.past_key_values).__name__,
    }


FP8_BLOCK = 128
FP8_E4M3_MAX = 448.0


def _fp8_block_quant(w, pow2=False):
    """Quantize a 2-D BF16/F32 matrix to e4m3 with one scale per 128x128 block,
    the released checkpoint's layout (`weight_block_size [128, 128]`,
    `weight_scale_inv` = the multiplier that restores the value). Returns
    (e4m3 tensor, scale_inv tensor [ceil(O/128), ceil(I/128)], dequantized w).
    The dequantized copy is what goes back into the model, so the reference
    the fixture emits is the arithmetic of the bytes on disk. pow2: the scale
    is the power of two that puts the block's largest value at or under 448,
    and every value must come back exactly (MXFP4 values do: e2m1 times a
    power of two)."""
    w32 = w.float()
    O, I = w32.shape
    nb_o, nb_i = (O + FP8_BLOCK - 1) // FP8_BLOCK, (I + FP8_BLOCK - 1) // FP8_BLOCK
    scale_inv = torch.empty(nb_o, nb_i, dtype=torch.float32)
    q = torch.empty(O, I, dtype=torch.float8_e4m3fn)
    deq = torch.empty(O, I, dtype=torch.float32)
    for bo in range(nb_o):
        for bi in range(nb_i):
            blk = w32[bo * FP8_BLOCK:(bo + 1) * FP8_BLOCK, bi * FP8_BLOCK:(bi + 1) * FP8_BLOCK]
            amax = blk.abs().max().clamp(min=1e-12)
            s = (amax / FP8_E4M3_MAX).item()
            if pow2:
                s = 2.0 ** math.ceil(math.log2(s))
            qb = (blk / s).to(torch.float8_e4m3fn)
            if pow2 and not torch.equal(qb.float() * s, blk):
                raise ValueError("an MXFP4 value is not exact in e4m3 under its block's power-of-two scale")
            q[bo * FP8_BLOCK:(bo + 1) * FP8_BLOCK, bi * FP8_BLOCK:(bi + 1) * FP8_BLOCK] = qb
            deq[bo * FP8_BLOCK:(bo + 1) * FP8_BLOCK, bi * FP8_BLOCK:(bi + 1) * FP8_BLOCK] = qb.float() * s
            scale_inv[bo, bi] = s
    return q, scale_inv, deq


def _fp8_experts_in_model(model, pow2=False):
    """Fake-quantize every routed expert matrix in place (dequantized values
    back into the BF16 parameters) and return {saved_name: (q, scale_inv)} for
    the shard rewrite. In memory the experts are two fused parameters per
    layer, `mlp.experts.gate_up_proj` [E, 2I, H] and `mlp.experts.down_proj`
    [E, H, I]; save_pretrained splits them into the per-expert
    `mlp.experts.<e>.{gate,up,down}_proj.weight` the release ships, so the
    returned names are the saved ones. Shared expert, router and everything
    dense stay BF16 like the release."""
    packed = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".mlp.experts.gate_up_proj"):
                base = name[: -len("gate_up_proj")]              # ...mlp.experts.
                E, twoI, H = param.shape; I = twoI // 2
                for e in range(E):
                    for kind, sl in (("gate_proj", slice(0, I)), ("up_proj", slice(I, twoI))):
                        q, scale_inv, deq = _fp8_block_quant(param.data[e, sl, :], pow2)
                        param.data[e, sl, :] = deq.to(param.dtype)
                        packed[f"{base}{e}.{kind}.weight"] = (q, scale_inv)
            elif name.endswith(".mlp.experts.down_proj"):
                base = name[: -len("down_proj")]
                E = param.shape[0]
                for e in range(E):
                    q, scale_inv, deq = _fp8_block_quant(param.data[e], pow2)
                    param.data[e] = deq.to(param.dtype)
                    packed[f"{base}{e}.down_proj.weight"] = (q, scale_inv)
    if not packed:
        raise RuntimeError("no routed expert parameters found to quantize")
    return packed


def _rewrite_shard_fp8(out: Path, packed):
    """Replace the BF16 expert tensors in model.safetensors with e4m3 bytes and
    BF16 `weight_scale_inv` sidecars, the way the release ships them. The
    safetensors writer groups tensors by dtype and sorts by name inside a
    group, which is what puts gate_proj.weight and up_proj.weight next to each
    other -- the adjacency the engine's native FP8 path requires."""
    from safetensors.torch import load_file, save_file
    path = out / "model.safetensors"
    source_tensors = load_file(str(path))
    # load_file returns tensors backed by a mapping of the source shard. On
    # Windows that mapping keeps the file open, so path.unlink() below fails.
    # Copy the small fixture tensors into independent storage, then release the
    # mapped tensors before replacing their source file.
    tensors = {name: tensor.clone() for name, tensor in source_tensors.items()}
    del source_tensors
    for name, (q, scale_inv) in packed.items():
        assert name in tensors, name
        tensors[name] = q.contiguous()
        tensors[name + "_scale_inv"] = scale_inv.to(torch.bfloat16).contiguous()
    # The release keeps a layer's gate/up expert tensors and its down_proj
    # tensors in different shards. Because the writer sorts BF16 before F8 and
    # by name within a dtype, that is what makes every layer's gate/up
    # weight_scale_inv sidecars one compact byte range and the down sidecars
    # another -- the invariant behind the engine's resident scale bank
    # (q38_prepare_expert_scale_bank). One file would interleave
    # down/gate/up per expert and silently send the engine down the
    # per-matrix fallback, so the fixture ships two shards plus the index.
    down = {k: v for k, v in tensors.items() if ".mlp.experts." in k and ".down_proj." in k}
    rest = {k: v for k, v in tensors.items() if k not in down}
    shards = {"model-00001-of-00002.safetensors": rest, "model-00002-of-00002.safetensors": down}
    weight_map = {}
    for fname, group in shards.items():
        save_file(group, str(out / fname), metadata={"format": "pt"})
        for k in group: weight_map[k] = fname
    path.unlink()
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": sum(v.numel() * v.element_size() for v in tensors.values())},
         "weight_map": weight_map}, indent=1), encoding="utf-8")
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic",
                                  "weight_block_size": [FP8_BLOCK, FP8_BLOCK],
                                  "fixture_note": "routed experts only, as in the release"}
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"fp8 experts: {len(packed)} matrices rewritten as F8_E4M3 + BF16 weight_scale_inv")


def _legacy_layer_types(node):
    """Rename "indexed_attention" back to "qwen_sparse_attention" in every
    *layer_types list (layer_types, mtp_layer_types, text_config / mtp nested);
    True when something changed."""
    changed = False
    if isinstance(node, dict):
        for key, value in node.items():
            if key.endswith("layer_types") and isinstance(value, list) and "indexed_attention" in value:
                node[key] = ["qwen_sparse_attention" if kind == "indexed_attention" else kind for kind in value]
                changed = True
            else:
                changed |= _legacy_layer_types(value)
    return changed


MTP_SEED_OFFSET = 0x4D5450      # "MTP": the head's weights come from their own stream
MTP_ROPE_THETA = 50000.0        # not the model's 10000, so a head on the wrong base shows


def _add_mtp(out: Path, config, seed, fp8_experts=False, expert_gain=1.0, model_base=False):
    """Add an MTP head with the release's tensor names to the saved fixture.

    Transformers has no MTP module (it ignores ``mtp.*`` on load), so the head
    is written here: random weights, drawn from a generator of their own after
    the model is saved, so the model, its tensors and ref.json are exactly
    those of the same fixture without ``--mtp``. The head's decoder layer has
    the tensors of the model's last attention layer (``mtp.layers.0.*``, same
    names after the layer prefix and same shapes); around it sit
    ``pre_fc_norm_embedding`` [H], ``pre_fc_norm_hidden`` [hc_count*H],
    ``fc_embedding`` and ``fc_hidden`` [H, H] and a ``hyper_connection_mixer``
    shaped like the model's. Norm weights get small random values (the
    model's are zero, Qwen4-Exp norms scale by 1+w) so a norm reading the
    wrong slice of its weight shows. With ``fp8_experts`` the head's routed
    experts are e4m3 with 128x128 block scales like the model's."""
    from safetensors.torch import load_file, save_file
    path = out / "model.safetensors"
    tensors = load_file(str(path))
    gen = torch.Generator().manual_seed(seed + MTP_SEED_OFFSET)
    attn = [i for i, kind in enumerate(config.layer_types) if kind != "linear_attention"
            and (i + 1) not in (config.ple_layer_ids or [])]
    source = f"model.layers.{attn[-1]}."
    std = config.initializer_range

    def draw(shape, scale):
        return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)

    head = {}
    for name in sorted(k for k in tensors if k.startswith(source)):
        shape = tuple(tensors[name].shape)
        suffix = name[len(source):]
        scale = 0.1 if len(shape) == 1 else std * (expert_gain if ".mlp.experts." in suffix else 1.0)
        head["mtp.layers.0." + suffix] = draw(shape, scale)
    H, W = config.hidden_size, config.hidden_size * config.hc_count
    head["mtp.pre_fc_norm_embedding.weight"] = draw((H,), 0.1)
    head["mtp.pre_fc_norm_hidden.weight"] = draw((W,), 0.1)
    head["mtp.fc_embedding.weight"] = draw((H, H), 0.1)
    head["mtp.fc_hidden.weight"] = draw((H, H), 0.1)
    for name in sorted(k for k in tensors if k.startswith("model.hyper_connection_mixer.")):
        shape = tuple(tensors[name].shape)
        head["mtp." + name[len("model."):]] = draw(shape, 0.1 if len(shape) == 1 else std)
    if fp8_experts:
        for name in sorted(k for k in head if ".mlp.experts." in k):
            q, scale_inv, _ = _fp8_block_quant(head[name])
            head[name] = q.contiguous()
            head[name + "_scale_inv"] = scale_inv.to(torch.bfloat16).contiguous()
    tensors.update(head)
    save_file(tensors, str(path), metadata={"format": "pt"})
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["mtp_num_hidden_layers"] = 1
    # model_base (--geometry): a GGUF stores one RoPE base for the model and its head, as
    # the release has (both 1e7), so the head takes the model's
    theta = cfg.get("rope_parameters", {}).get("rope_theta", 10000.0) if model_base else MTP_ROPE_THETA
    cfg["mtp"] = {"layer_types": ["full_attention"], "rope_theta": theta, "hybrid": True}
    cfg["mtp_use_dedicated_embeddings"] = False
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"mtp head: {len(head)} tensors (decoder layer shaped like {source}*)")


def _int4_experts_in_model(model, out: Path):
    """Write the int4-g64 sidecar of the fixture just saved, with the converter
    the real model goes through (tools/convert_qwen38_experts_int4.py), then read its bytes
    back and put the dequantized experts into the model in place, in float32:
    every int4 value (code times an f32 scale) is exact there, and the other
    BF16 weights widen exactly, so the reference computed afterwards is the
    arithmetic of the sidecar with nothing rounded on the way. In BF16 the
    reference's own rounding would be larger than the gap it has to see."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import convert_qwen38_experts_int4 as int4
    from safetensors.numpy import load_file
    sidecar = Path(int4.convert(str(out), workers=1))
    model.float()
    stored = {}
    for path in sorted(sidecar.glob("*.safetensors")):
        stored.update(load_file(str(path)))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".mlp.experts.gate_up_proj"):
                base = name[: -len("gate_up_proj")]
                E, twoI, H = param.shape; I = twoI // 2
                parts = (("gate_proj", slice(0, I), H), ("up_proj", slice(I, twoI), H))
            elif name.endswith(".mlp.experts.down_proj"):
                base = name[: -len("down_proj")]
                E, H, I = param.shape
                parts = (("down_proj", slice(0, H), I),)
            else:
                continue
            for e in range(E):
                for kind, rows, cols in parts:
                    key = f"{base}{e}.{kind}.weight"
                    codes = int4.unpack_planar(stored[key], cols)
                    values = int4.dequantize(codes, stored[key + ".qs"])
                    param.data[e, rows, :] = torch.from_numpy(values)
    print(f"int4 experts: {sidecar} written, the model now holds its dequantized values")


E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _mxfp4_quant(w):
    """[rows, cols] -> (e2m1 nibbles U8 [rows, ceil(cols/2)], E8M0 scales U8 [rows, ceil(cols/32)],
    the values f32 [rows, cols]), rounded as the OCP MX spec says: per 32 inputs the exponent
    floor(log2(amax)) - 2, each value to the nearest e2m1 (ties to the even code, above 6 to 6),
    no -0. The low nibble is the even column; a short last group is padded with zeros."""
    w = w.double()
    rows, cols = w.shape
    ng = -(-cols // 32)
    g = torch.nn.functional.pad(w, (0, ng * 32 - cols)).reshape(rows, ng, 32)
    amax = g.abs().amax(-1)
    e = torch.where(amax > 0, torch.floor(torch.log2(amax.clamp(min=1e-300))) - 2, torch.full_like(amax, -127))
    e = e.clamp(-127, 127)
    x = (g / torch.exp2(e)[..., None]).abs().clamp(max=6.0)
    grid = torch.tensor(E2M1_GRID, dtype=torch.float64)
    d = (x[..., None] - grid).abs()
    near = d == d.amin(-1, keepdim=True)
    idx = torch.arange(8)
    code = torch.where(near & (idx % 2 == 0), idx, torch.full_like(idx, 8)).amin(-1)
    code = torch.where(code == 8, near.int().argmax(-1), code)
    nib = torch.where((g < 0) & (code > 0), code | 8, code).to(torch.uint8).reshape(rows, ng * 32)
    values = (torch.where(nib >= 8, -1.0, 1.0).double() * grid[(nib & 7).long()]).reshape(rows, ng, 32)
    values = (values * torch.exp2(e)[..., None]).reshape(rows, ng * 32)[:, :cols].float()
    nib = nib[:, : -(-cols // 2) * 2]
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
    return packed, (e + 127).to(torch.uint8).contiguous(), values


def _mxfp4_experts_in_model(model):
    """Round every routed expert matrix to MXFP4 in place (the values go back into the BF16
    parameters, where they are exact) and return {saved name: (nibbles, scales)} for the Quark
    shard, named as save_pretrained splits the fused parameters (see _fp8_experts_in_model)."""
    packed = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".mlp.experts.gate_up_proj"):
                base = name[: -len("gate_up_proj")]
                I = param.shape[1] // 2
                parts = (("gate_proj", slice(0, I)), ("up_proj", slice(I, 2 * I)))
            elif name.endswith(".mlp.experts.down_proj"):
                base = name[: -len("down_proj")]
                parts = (("down_proj", slice(None)),)
            else:
                continue
            for e in range(param.shape[0]):
                for kind, rows in parts:
                    nibbles, scales, values = _mxfp4_quant(param.data[e, rows, :])
                    param.data[e, rows, :] = values.to(param.dtype)
                    if not torch.equal(param.data[e, rows, :].float(), values):
                        raise ValueError("an MXFP4 value is not exact in the model's dtype")
                    packed[f"{base}{e}.{kind}.weight"] = (nibbles, scales)
    if not packed:
        raise RuntimeError("no routed expert parameters found to quantize")
    return packed


def _mxfp4_quark_and_sidecar(out: Path, packed):
    """Write the experts as AMD's Quark checkpoint names them (quark/model.safetensors: U8 e2m1
    nibbles <...>.weight and U8 E8M0 scales <...>.weight_scale, with config.json), then the
    experts-mxfp4/ sidecar through the converter the real model goes through."""
    from safetensors.torch import save_file
    quark = out / "quark"
    quark.mkdir()
    tensors = {}
    for name, (nibbles, scales) in packed.items():
        tensors[name] = nibbles
        tensors[name[: -len(".weight")] + ".weight_scale"] = scales
    save_file(tensors, str(quark / "model.safetensors"), metadata={"format": "pt"})
    shutil.copyfile(out / "config.json", quark / "config.json")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import convert_qwen38_experts_mxfp4 as mxfp4
    sidecar = mxfp4.convert(str(out), str(quark))
    print(f"mxfp4 experts: {len(packed)} matrices in quark/, {sidecar} written")


# --geometry gguf-256, for the GGUF oracle: every matrix whose rows a ggml type blocks
# (the input width) is a whole number of 256 weights, so the K and i-quant types apply to
# all of them, and 32 value : 16 key DeltaNet heads, so llama.cpp's value-head reorder is
# really exercised. The vocabulary is 320 so a byte tokenizer fits in it.
GEOMETRIES = {
    "gguf-256": dict(vocab_size=320, hidden_size=256, num_attention_heads=4, num_key_value_heads=2,
                     head_dim=64, linear_key_head_dim=8, linear_value_head_dim=8,
                     linear_num_key_heads=16, linear_num_value_heads=32, hc_lowrank=256,
                     ple_embed_dim=256, indexer_head_dim=64, num_experts=8,
                     moe_intermediate_size=256, shared_expert_intermediate_size=256),
}


def build(out: Path, prompt_ids=None, max_new=8, seed=SEED, emit_ref=True, fp8_experts=False,
          int4_experts=False, expert_gain=1.0, mtp=False, ple_layer=1, geometry=None, mxfp4_experts=False, model_classes=None):
    if max_new < 1:
        raise ValueError("max_new must be at least 1")
    if mxfp4_experts and int4_experts:
        raise ValueError("--mxfp4-experts and --int4-experts make two different fixtures")
    fp8_experts = fp8_experts or mxfp4_experts
    random.seed(seed)
    torch.manual_seed(seed)
    transformers, ModelCls, ConfigCls = model_classes or _classes()

    # Four layers exercise both token mixers; layer 0 is a PLE-enabled GDN
    # layer and layers 1/3 are QSA layers.  All dimensions are intentionally
    # small, but the relationships are the production relationships.
    # --ple-layer moves the PLE (one-based, as the config counts it): the
    # partial Vulkan chain's tests put it past the layers on the device.
    if not 1 <= ple_layer <= 4:
        raise ValueError("ple_layer must be in 1..4 (one-based)")
    shape = dict(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
        partial_rotary_factor=0.5,
        layer_types=[
            "linear_attention",
            "qwen_sparse_attention",
            "linear_attention",
            "qwen_sparse_attention",
        ],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        hc_count=4,
        hc_lowrank=8,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=2,
        ple_layer_ids=[ple_layer],  # one-based; layer 0 (GDN) by default
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=4,
        indexer_budget=4,
        indexer_compress_ratio=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        norm_topk_prob=True,
        output_gate_type="sigmoid",
        attention_bias=False,
        attention_dropout=0.0,
        tie_word_embeddings=False,
        use_cache=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    if geometry:
        shape.update(GEOMETRIES[geometry])
    config = ConfigCls(**shape)
    model = ModelCls(config)
    # The released checkpoint is BF16.  Materialize the fixture in BF16 before
    # saving so the digest emitted here is exactly reproducible after a
    # save/load round trip (and follows the production arithmetic path).
    if geometry:
        # The oracle must see every per-channel vector: at the default initialization the
        # norms, A_log and dt_bias are constant, so a permuted or swapped one would go
        # unnoticed. Give them values of their own, from their own seed.
        gen = torch.Generator().manual_seed(seed + 7)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.ndim == 1 or name.endswith(("A_log", "dt_bias")):
                    param.add_(0.2 * torch.randn(param.shape, generator=gen))
    model = model.to(dtype=torch.bfloat16)
    model.eval()
    if expert_gain != 1.0:
        # At the default initialization the routed experts barely reach the
        # logits: zeroing them all moves the final logits less than the
        # oracle's tolerance (cosine 0.99994), so no end-to-end check can see
        # their arithmetic. With a gain of 3 (applied before any quantization,
        # so the scaled values simply are the fixture's experts) the int4
        # fixture's FP8 and int4 references part after the third generated
        # token, and the token gate itself tells one representation from the
        # other. At 4 a routing near-tie flips between the C engine and the
        # reference.
        with torch.no_grad():
            for name, param in model.named_parameters():
                if ".mlp.experts." in name:
                    param.mul_(expert_gain)
    # --mxfp4-experts: the experts become MXFP4 values first; the FP8 shards then hold exactly
    # those values (power-of-two block scales), so ref.json is the reference of both the FP8
    # snapshot and its experts-mxfp4/ sidecar.
    mx_packed = _mxfp4_experts_in_model(model) if mxfp4_experts else None
    packed = _fp8_experts_in_model(model, pow2=mxfp4_experts) if fp8_experts else None
    out.mkdir(parents=True, exist_ok=True)
    # A sidecar left by an earlier run belongs to the weights it was converted
    # from, and qwen38 picks it up by itself: regenerating the fixture drops it.
    for stale in ("experts-int4g64", "experts-mxfp4", "quark"):
        shutil.rmtree(out / stale, ignore_errors=True)
    model.save_pretrained(str(out), safe_serialization=True)
    # transformers > 5.16.1 saves the QSA layers as "indexed_attention"; keep the
    # name qwen38_core.h and family_registry.py read (5.16.1 output is untouched).
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if _legacy_layer_types(cfg):
        cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if geometry:
        # Transformers saves "qwen_sparse_attention"; the release's config.json says
        # "full_attention", and llama.cpp's converter writes the indexer's compress ratio
        # only for those
        cfg_path = out / "config.json"
        cfg_json = json.loads(cfg_path.read_text())
        cfg_json["layer_types"] = ["full_attention" if t == "qwen_sparse_attention" else t
                                   for t in cfg_json["layer_types"]]
        cfg_path.write_text(json.dumps(cfg_json, indent=2) + "\n")
    if mtp:
        _add_mtp(out, config, seed, fp8_experts=fp8_experts, expert_gain=expert_gain, model_base=bool(geometry))
    if packed:
        _rewrite_shard_fp8(out, packed)
    if mx_packed:
        _mxfp4_quark_and_sidecar(out, mx_packed)

    if prompt_ids is None:
        prompt_ids = [1, 3, 4, 5, 6]
    if not prompt_ids or any(token < 0 or token >= config.vocab_size for token in prompt_ids):
        raise ValueError(f"prompt ids must be in [0, {config.vocab_size}) and non-empty")

    payload = {
        "schema_version": 2,
        "model": "qwen38_tiny",
        "seed": seed,
        "transformers_version": transformers.__version__,
        "text_only": True,
        "fp8_experts": bool(fp8_experts),
        **({"mxfp4_experts": True} if mxfp4_experts else {}),
        **({"expert_gain": expert_gain} if expert_gain != 1.0 else {}),
        "naming": f"upstream {ModelCls.__name__} (no model.language_model prefix)",
        "config_summary": {
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "layer_types": config.layer_types,
            "ple_layer_ids": config.ple_layer_ids,
            "num_experts": config.num_experts,
            "num_experts_per_tok": config.num_experts_per_tok,
            "tie_word_embeddings": config.tie_word_embeddings,
        },
    }
    if mxfp4_experts:
        # in float32, as the int4 reference: the weights widen exactly, and a BF16 reference
        # rounds by more (cosine 0.9965 against the engine on this fixture) than the gap the
        # gate has to see
        model.float()
        payload["reference_dtype"] = "float32"
    payload.update(_reference(model, prompt_ids, max_new))
    if emit_ref:
        ref_path = out / "ref.json"
        ref_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Reference written to {ref_path}")
    if int4_experts:
        _int4_experts_in_model(model, out)
        payload["int4_experts"] = True
        payload["reference_dtype"] = "float32"
        payload.update(_reference(model, prompt_ids, max_new))
        if emit_ref:
            ref_path = out / "ref_int4.json"
            ref_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"int4 reference written to {ref_path}")
    print(f"Tiny Qwen3.8 fixture written to {out}")
    print(f"prompt_ids={payload['prompt_ids']}")
    print(f"full_ids={payload['full_ids']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Output model directory")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-new", type=int, default=8)
    parser.add_argument("--prompt-ids", help="Comma-separated token IDs")
    parser.add_argument("--no-ref", action="store_true", help="Do not emit ref.json")
    parser.add_argument("--fp8-experts", action="store_true",
                        help="routed experts as F8_E4M3 with 128x128 block weight_scale_inv "
                             "sidecars (the release layout); the reference uses the same "
                             "quantized values")
    parser.add_argument("--expert-gain", type=float, default=1.0,
                        help="scale the routed experts so they visibly move the logits "
                             "(the int4 fixture uses 3)")
    parser.add_argument("--int4-experts", action="store_true",
                        help="also convert the routed experts to the experts-int4g64/ sidecar "
                             "and write ref_int4.json, the reference of the dequantized sidecar")
    parser.add_argument("--mxfp4-experts", action="store_true",
                        help="round the routed experts to MXFP4, write them as AMD's Quark checkpoint "
                             "names them (quark/) and as FP8 shards holding the same values exactly, "
                             "and convert quark/ into the experts-mxfp4/ sidecar; ref.json is the "
                             "reference of those values")
    parser.add_argument("--ple-layer", type=int, default=1,
                        help="the PLE layer, one-based as in the config (default 1: layer 0)")
    parser.add_argument("--geometry", choices=sorted(GEOMETRIES),
                        help="wider shapes for an oracle (gguf-256: the GGUF types)")
    parser.add_argument("--mtp", action="store_true",
                        help="add an MTP head (mtp.*, random weights from their own seed) with the "
                             "release's tensor names; the model and ref.json do not change")
    args = parser.parse_args()
    prompt = [int(x) for x in args.prompt_ids.split(",") if x.strip()] if args.prompt_ids else None
    build(args.out, prompt_ids=prompt, max_new=args.max_new, seed=args.seed, emit_ref=not args.no_ref,
          fp8_experts=args.fp8_experts, int4_experts=args.int4_experts,
          expert_gain=args.expert_gain, mtp=args.mtp, ple_layer=args.ple_layer,
          geometry=args.geometry, mxfp4_experts=args.mxfp4_experts)


if __name__ == "__main__":
    main()
