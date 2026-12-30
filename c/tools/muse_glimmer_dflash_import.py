#!/usr/bin/env python3
"""Muse Glimmer 1.5's DFlash-2 drafter: GGUF -> the safetensors directory df_load reads.

The Muse-Glimmer-1.5-30B assistant (DFlash-2 drafter, 2.8B, 81 tensors) ships only as a GGUF
with the dflash.* metadata namespace and blk.<n>.* tensor names. Colibri's DFlash2 loader
(c/dflash_cuda.h, df_load) reads a HuggingFace-style directory instead: config.json with a
dflash_config block, and *.safetensors shards under z-lab's DFlash2 names (layers.N.self_attn.q_proj,
candidate_selector.*). This importer bridges the two, following the --dflash-dir path of
tools/convert_basalt_to_gguf.py (the proven writer of the same directory):

  * 2-D matrices keep their flat bytes and take the REVERSED GGUF shape (ggml's ne order is
    torch's reversed): attn_q [D, qo] becomes self_attn.q_proj [qo, D], which is what
    df_upload_q8's [O][I] row-major read expects;
  * F32 and BF16 tensors are copied byte for byte (the BF16 codebooks stay BF16: df_load reads
    them raw as uint16 and indexes A[prev * rank + j]); quantized tensors (Q4_K, Q8_0, ...) are
    dequantized to F32 (or BF16 with --dtype bf16) through gguf_dequant -- df_upload_q8 re-rounds
    them to its own Q8_0 rows on the device anyway;
  * conv base kernels [D, 2, 2] are copied flat as [4, D]: dfconv reads w[b_off + tap * D + c]
    with the pre conv at b_off and the post at b_off + 2 * D, i.e. rows [pre_t0, pre_t1, post_t0,
    post_t1] -- the GGUF's (phase, tap) ne order lands in that order as-is;
  * enc.output_norm.weight -> hidden_norm.weight (the norm df_load applies to fc's output),
    output_norm.weight -> norm.weight (the drafter's final norm before the target's lm_head);
  * selector codebooks [rank, V] become [V, rank] (df_load indexes them per token);
  * config.json carries everything df_load parses: the geometry at the top level, the drafter's
    knobs under dflash_config. target_layer_ids are the GGUF's values AS-IS (Colibri's df_tap taps
    the target's INPUT rows; llama.cpp's +1 convention is not applied).

Usage:
  python3 tools/muse_glimmer_dflash_import.py --gguf DRAFTER.gguf --out OUT_DIR [--dtype f32|bf16] [--overwrite]
  python3 tools/muse_glimmer_dflash_import.py --gguf DRAFTER.gguf --out OUT_DIR --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_dequant import dequantize
from gguf_reader import (
    GGML_TYPE_BF16,
    GGML_TYPE_F32,
    GGUFError,
    GGUFReader,
)


class DrafterError(Exception):
    pass


# blk.<n>.<suffix> -> df_load's layers.<n>.<name> (z-lab DFlash2 names; the same table
# convert_basalt_to_gguf.py's DF_LAYER writes for COLI_DFLASH)
DF_LAYER = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_conv_base": "attention_conv.base_kernel",
    "ffn_conv_base": "mlp_conv.base_kernel",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
}
# top-level GGUF names -> df_load's names. enc.output_norm is the norm df_load applies to fc's
# output (hidden_norm); output_norm is the drafter's final norm before the target's lm_head.
DF_GLOBAL = {
    "fc.weight": "fc.weight",
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}
CONV_BASE = ("attn_conv_base", "ffn_conv_base")            # [D, 2, 2] -> [4, D], flat as-is
RAW_TYPES = {GGML_TYPE_F32: "F32", GGML_TYPE_BF16: "BF16"}  # copied byte for byte
ESZ = {"F32": 4, "BF16": 2}


def bf16_round(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits, to nearest with ties to even (finite inputs)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def _meta_int(meta: dict, key: str) -> int:
    if key not in meta:
        raise DrafterError("the GGUF's metadata lacks %s" % key)
    return int(meta[key])


def convert(gguf_path: str, out_dir: str, dtype: str, dry_run: bool = False) -> dict:
    reader = GGUFReader(gguf_path)
    meta = reader.metadata
    A = "dflash."
    D = _meta_int(meta, A + "embedding_length")
    L = _meta_int(meta, A + "block_count")
    H = _meta_int(meta, A + "attention.head_count")
    KV = _meta_int(meta, A + "attention.head_count_kv")
    hd = _meta_int(meta, A + "attention.key_length")
    I = _meta_int(meta, A + "feed_forward_length")
    bs = _meta_int(meta, A + "block_size")
    gs = _meta_int(meta, A + "conv_group_size")
    rank = _meta_int(meta, A + "selector_rank")
    topk = _meta_int(meta, A + "selector_top_k")
    if A + "target_layers" not in meta:
        raise DrafterError("the GGUF's metadata lacks dflash.target_layers")
    tl = [int(x) for x in meta[A + "target_layers"]]
    eps = float(meta[A + "attention.layer_norm_rms_epsilon"])
    theta = float(meta[A + "rope.freq_base"])
    causal = bool(meta.get(A + "attention.causal", False))
    if "tokenizer.ggml.mask_token_id" not in meta:
        raise DrafterError("the GGUF has no tokenizer.ggml.mask_token_id")
    mask = int(meta["tokenizer.ggml.mask_token_id"])
    if "tokenizer.ggml.tokens" not in meta:
        raise DrafterError("the GGUF has no tokenizer.ggml.tokens (the vocabulary size)")
    V = len(meta["tokenizer.ggml.tokens"])
    nt = len(tl)

    # df_load's own guards, mirrored here so a bad drafter fails at conversion, not on the GPU
    if not (1 <= L <= 16 and 1 <= nt <= 8 and 2 <= bs <= 16 and 1 <= topk <= 32 and 1 <= rank <= 512):
        raise DrafterError("drafter geometry out of df_load's range (L=%d nt=%d bs=%d topk=%d rank=%d)" % (L, nt, bs, topk, rank))
    if D % gs or H % KV or hd % 2 or D % 32 or I % 32 or (H * hd) % 32 or (KV * hd) % 32 or (4 * (D // gs)) % 32 or (nt * D) % 32:
        raise DrafterError("a dimension df_upload_q8's 32-row blocks cannot take (D=%d gs=%d H=%d KV=%d hd=%d I=%d)" % (D, gs, H, KV, hd, I))
    if not (0 <= mask < V):
        raise DrafterError("mask_token_id %d outside the vocabulary %d" % (mask, V))

    qo, kvo = H * hd, KV * hd  # noqa: F841 — used by verify() via cfg
    cfg = {"architectures": ["DFlash2DraftModel"], "hidden_size": D, "vocab_size": V,
           "num_hidden_layers": L, "num_attention_heads": H, "num_key_value_heads": KV,
           "head_dim": hd, "intermediate_size": I, "rms_norm_eps": eps,
           "rope_parameters": {"rope_theta": theta}, "is_causal": causal,
           "dflash_config": {"block_size": bs, "mask_token_id": mask, "target_layer_ids": tl,
                             "conv_group_size": gs, "selector_rank": rank, "selector_top_k": topk},
           "converted_from": "the Muse Glimmer 1.5 DFlash-2 drafter GGUF, by tools/muse_glimmer_dflash_import.py"}

    # every GGUF tensor -> (hf name, shape); the flat bytes follow the same order
    items, seen = [], set()
    for t in reader.tensors:
        name = t["name"]
        dims = [int(x) for x in t["dims"]]
        while len(dims) > 1 and dims[-1] == 1:
            dims.pop()                       # the Q8_0 export's trailing [1, 1] conv dims
        m = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
        if m:
            suf = m.group(2)
            if suf not in DF_LAYER:
                raise DrafterError("%s: a drafter tensor this importer does not know" % name)
            hf = "layers.%s.%s" % (m.group(1), DF_LAYER[suf])
            shape = [4, D] if suf in CONV_BASE else (list(reversed(dims)) if len(dims) == 2 else dims)
        elif name in DF_GLOBAL:
            hf = DF_GLOBAL[name]
            shape = list(reversed(dims)) if len(dims) == 2 else dims
        else:
            raise DrafterError("%s: a tensor outside the dflash.* drafter namespace" % name)
        if hf in seen:
            raise DrafterError("%s: two GGUF tensors map to %s" % (name, hf))
        seen.add(hf)
        items.append((hf, t, shape, int(np.prod(dims)) if dims else 1))

    # the full expected set, so a missing tensor fails here rather than at df_load
    want = {"fc.weight", "hidden_norm.weight", "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}
    for l in range(L):
        for hf in DF_LAYER.values():
            want.add("layers.%d.%s" % (l, hf))
    if missing := sorted(want - seen):
        raise DrafterError("the GGUF lacks %d expected tensor(s): %s" % (len(missing), ", ".join(missing[:6])))

    if dry_run:
        return {"tensors": len(items), "bytes": 0, "config": cfg}

    header, parts, off = {}, [], 0
    # df_load reads the selector codebooks with st_read_raw after checking dtype == 0 (BF16);
    # they must be BF16 regardless of the --dtype flag.
    CODEBOOKS = frozenset(("candidate_selector.predecessor_codebook",
                           "candidate_selector.successor_codebook"))

    for hf, t, shape, numel in items:
        ty = t["ggml_type"]
        is_cb = hf in CODEBOOKS
        if ty in RAW_TYPES:
            dt = RAW_TYPES[ty]
            raw = reader.read_tensor(t)
            if len(raw) != numel * ESZ[dt]:
                raise DrafterError("%s: %d bytes for %d %s values" % (hf, len(raw), numel, dt))
            if is_cb and dt != "BF16":
                # F32 codebook -> BF16 (df_load requires dtype == 0)
                vals = np.frombuffer(raw, dtype="<f4").astype(np.float32)
                raw = bf16_round(vals).tobytes()
                dt = "BF16"
        else:
            dt = "BF16" if is_cb else ("F32" if dtype == "f32" else "BF16")
            vals = dequantize(reader.read_tensor(t), ty, numel)
            raw = vals.astype("<f4").tobytes() if dt == "F32" else bf16_round(vals).tobytes()
        header[hf] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + numel * ESZ[dt]]}
        parts.append(raw)
        off += numel * ESZ[dt]

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    tmp = os.path.join(out_dir, "model.safetensors.partial")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb)
        for raw in parts:
            f.write(raw)
    os.replace(tmp, os.path.join(out_dir, "model.safetensors"))
    return {"tensors": len(header), "bytes": off, "config": cfg}


def verify(out_dir: str, cfg: dict) -> None:
    """Reopen what was written and check it against df_load's expectations."""
    d = cfg["dflash_config"]
    D, L = cfg["hidden_size"], cfg["num_hidden_layers"]
    hd, H, KV, I = cfg["head_dim"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["intermediate_size"]
    V, rank = cfg["vocab_size"], d["selector_rank"]
    qo, kvo, G = H * hd, KV * hd, D // d["conv_group_size"]
    with open(os.path.join(out_dir, "config.json"), encoding="utf-8") as f:
        back = json.load(f)
    for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
              "head_dim", "intermediate_size", "vocab_size", "rms_norm_eps", "is_causal"):
        if back.get(k) != cfg[k]:
            raise DrafterError("config.json: %s came back as %r" % (k, back.get(k)))
    for k in ("block_size", "mask_token_id", "target_layer_ids", "conv_group_size", "selector_rank", "selector_top_k"):
        if back["dflash_config"].get(k) != d[k]:
            raise DrafterError("config.json: dflash_config.%s came back as %r" % (k, back["dflash_config"].get(k)))
    if not isinstance(back.get("rope_parameters", {}).get("rope_theta"), (int, float)):
        raise DrafterError("config.json: rope_parameters.rope_theta missing")
    with open(os.path.join(out_dir, "model.safetensors"), "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))
    header.pop("__metadata__", None)
    want = {"fc.weight": ("D", D, D * len(d["target_layer_ids"])), "hidden_norm.weight": ("F32", D),
            "norm.weight": ("F32", D),
            "candidate_selector.hidden_projection.weight": ("M", rank, D),
            "candidate_selector.predecessor_codebook": ("CB", V, rank),
            "candidate_selector.successor_codebook": ("CB", V, rank)}
    for l in range(L):
        p = "layers.%d." % l
        want.update({p + "input_layernorm.weight": ("F32", D), p + "post_attention_layernorm.weight": ("F32", D),
                     p + "self_attn.q_norm.weight": ("F32", hd), p + "self_attn.k_norm.weight": ("F32", hd),
                     p + "attention_conv.base_kernel": ("F32", 4 * D), p + "mlp_conv.base_kernel": ("F32", 4 * D),
                     p + "self_attn.q_proj.weight": ("M", qo, D), p + "self_attn.k_proj.weight": ("M", kvo, D),
                     p + "self_attn.v_proj.weight": ("M", kvo, D), p + "self_attn.o_proj.weight": ("M", D, qo),
                     p + "mlp.gate_proj.weight": ("M", I, D), p + "mlp.up_proj.weight": ("M", I, D),
                     p + "mlp.down_proj.weight": ("M", D, I),
                     p + "attention_conv.kernel_projection.weight": ("M", 4 * G, D),
                     p + "mlp_conv.kernel_projection.weight": ("M", 4 * G, D)})
    if set(header) != set(want):
        raise DrafterError("the shard holds %d tensors, expected %d (missing: %s)"
                           % (len(header), len(want), ", ".join(sorted(set(want) - set(header))[:6])))
    for name, spec in want.items():
        t = header[name]
        kind = spec[0]
        if kind == "F32" and (t["dtype"] != "F32" or t["shape"] != [spec[1]]):
            raise DrafterError("%s: %s %s, expected F32 [%d]" % (name, t["dtype"], t["shape"], spec[1]))
        if kind == "CB" and (t["dtype"] != "BF16" or t["shape"] != [spec[1], spec[2]]):
            raise DrafterError("%s: %s %s, expected BF16 [%d, %d]" % (name, t["dtype"], t["shape"], spec[1], spec[2]))
        if kind == "M" and (t["dtype"] not in ("F32", "BF16") or t["shape"] != [spec[1], spec[2]]):
            raise DrafterError("%s: %s %s, expected [%d, %d]" % (name, t["dtype"], t["shape"], spec[1], spec[2]))
        if kind == "D" and (t["dtype"] not in ("F32", "BF16") or t["shape"] != [spec[1], spec[2]]):
            raise DrafterError("%s: %s %s, expected [%d, %d]" % (name, t["dtype"], t["shape"], spec[1], spec[2]))
        a, b = t["data_offsets"]
        if b - a != int(np.prod(t["shape"])) * ESZ[t["dtype"]]:
            raise DrafterError("%s: data_offsets %s do not match shape %s dtype %s" % (name, t["data_offsets"], t["shape"], t["dtype"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the DFlash-2 drafter GGUF (dflash.* namespace)")
    ap.add_argument("--out", default=None,
                    help="the safetensors directory to write (config.json + model.safetensors); "
                         "not required with --dry-run")
    ap.add_argument("--dtype", choices=("f32", "bf16"), default="f32",
                    help="storage dtype for dequantized tensors (default f32, as convert_basalt_to_gguf.py; "
                         "bf16 halves the directory)")
    ap.add_argument("--overwrite", action="store_true", help="write into a non-empty OUT_DIR")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate header, metadata, and tensor names/shapes without reading tensor data or writing files")
    a = ap.parse_args(argv)
    if not a.dry_run and not a.out:
        ap.error("--out is required unless --dry-run")
    if not a.dry_run and os.path.isdir(a.out) and os.listdir(a.out) and not a.overwrite:
        print("%s: not empty (pass --overwrite)" % a.out, file=sys.stderr)
        return 2
    try:
        res = convert(a.gguf, a.out, a.dtype, dry_run=a.dry_run)
        if not a.dry_run:
            verify(a.out, res["config"])
    except (DrafterError, GGUFError) as exc:
        print("muse_glimmer_dflash_import: %s" % exc, file=sys.stderr)
        return 1
    if a.dry_run:
        cfg = res["config"]
        d = cfg["dflash_config"]
        print("dry-run OK: %d tensors, geometry D=%d L=%d H=%d KV=%d hd=%d I=%d V=%d bs=%d gs=%d rank=%d topk=%d nt=%d"
              % (res["tensors"], cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"],
                 cfg["num_key_value_heads"], cfg["head_dim"], cfg["intermediate_size"], cfg["vocab_size"],
                 d["block_size"], d["conv_group_size"], d["selector_rank"], d["selector_top_k"],
                 len(d["target_layer_ids"])))
        print("  target_layer_ids=%s  mask_token_id=%d  is_causal=%s  rope_theta=%s"
              % (d["target_layer_ids"], d["mask_token_id"], cfg["is_causal"],
                 cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta"))))
    else:
        print("%s: %d tensors, %.1f MB -> %s (COLI_DFLASH=%s)"
              % (os.path.basename(a.gguf), res["tensors"], res["bytes"] / 1e6, a.out, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())