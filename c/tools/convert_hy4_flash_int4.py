#!/usr/bin/env python3
"""Convert a Tencent Hy4-Flash (hy_v4_flash) HF safetensors checkpoint into a
Colibri native int4g64 snapshot readable by hy4_flash.c.

Tensor layout produced (identical logical names to st_gguf.h's hy_v4_flash map):
  - Routed experts (mlp.experts.<e>.{gate,up,down}_proj.weight) -> int4g64
    (packed U8 [O, I/2], low nibble = even col, offset +8, plus .qs F32 [O, ceil(I/64)])
  - Dense projections (MLA, indexer, shared experts, dense FFN, latent down/up)
    -> BF16 passthrough by default, or int4g64 with --quant-dense
  - kv_b_proj.weight -> split into absorbed k_b_proj.weight [n_head, kv_lora, qk_nope]
    and v_b_proj.weight [n_head, v_head_dim, kv_lora]
  - Norms, biases, sinks, router, iHC weights, small Engram params -> F32
  - Engram multi_head_embedding tables -> concatenated into engram.embed.weight
    (streamed from disk at inference time, never loaded whole into RAM) + hy4_engram.json
  - Vision tower (vit.*) and MTP layers (model.mtp_layers.*) -> skipped

Usage:
  python3 tools/convert_hy4_flash_int4.py --indir HF_DIR --outdir OUT_DIR [--group-size 64] [--quant-dense]
  python3 tools/convert_hy4_flash_int4.py --selftest
"""
import argparse
import glob
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

ENGRAM_SEED_STRIDE = 10007

DTYPE_INFO = {
    "F32":  (np.float32, 4),
    "F16":  (np.float16, 2),
    "BF16": (np.uint16,  2),
    "U8":   (np.uint8,   1),
    "I8":   (np.int8,    1),
    "I32":  (np.int32,   4),
    "I64":  (np.int64,   8),
}


# ---------- pure-Python safetensors I/O (zero torch/safetensors dependency) ----------

def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    # round-to-nearest-even
    rounding = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + rounding) >> 16).astype(np.uint16)


def read_safetensors_header(path: Path):
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen).decode("utf-8"))
    return header, 8 + hlen


def read_tensor_f32(path: Path, data_start: int, meta: dict) -> np.ndarray:
    dtype = meta["dtype"]
    shape = tuple(meta["shape"])
    off0, off1 = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + off0)
        raw = f.read(off1 - off0)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "BF16":
        return bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(shape))
    raise ValueError(f"unsupported source dtype {dtype}")


def read_tensor_raw(path: Path, data_start: int, meta: dict) -> tuple[str, tuple, bytes]:
    off0, off1 = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + off0)
        raw = f.read(off1 - off0)
    return meta["dtype"], tuple(meta["shape"]), raw


def write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple, bytes]]):
    header = {"__metadata__": {"format": "colibri-hy4-int4g64"}}
    offset = 0
    order = sorted(tensors.keys())
    for name in order:
        dtype, shape, raw = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hbytes)) % 8
    hbytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for name in order:
            f.write(tensors[name][2])


# ---------- quantization (matches quant.h matmul_i4_grouped) ----------

def quant_int4_grouped(w: np.ndarray, gs: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """w: f32 [O, I], I even -> (packed U8 [O, I/2], scales F32 [O, ceil(I/gs)]).
    Low nibble = even col, high nibble = odd col, offset +8 (q in [-8, 7])."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    O, I = w.shape
    if I % 2 != 0:
        raise ValueError(f"int4 requires even input dim, got {I}")
    ng = (I + gs - 1) // gs
    scales = np.empty((O, ng), dtype=np.float32)
    q = np.empty((O, I), dtype=np.int32)
    for g in range(ng):
        c0 = g * gs
        c1 = min(c0 + gs, I)
        blk = w[:, c0:c1]
        s = np.abs(blk).max(axis=1, keepdims=True) / 7.0
        s = np.where(s < 1e-8, 1e-8, s).astype(np.float32)
        scales[:, g] = s[:, 0]
        q[:, c0:c1] = np.clip(np.rint(blk / s), -8, 7).astype(np.int32)
    lo = (q[:, 0::2] + 8).astype(np.uint8)
    hi = (q[:, 1::2] + 8).astype(np.uint8)
    return np.ascontiguousarray(lo | (hi << 4)), np.ascontiguousarray(scales)


def dequant_int4_grouped(q4: np.ndarray, scales: np.ndarray, I: int, gs: int = 64) -> np.ndarray:
    O = q4.shape[0]
    lo = (q4 & 0x0F).astype(np.int32) - 8
    hi = (q4 >> 4).astype(np.int32) - 8
    q = np.empty((O, I), dtype=np.float32)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    out = np.empty_like(q)
    ng = scales.shape[1]
    for g in range(ng):
        c0 = g * gs
        c1 = min(c0 + gs, I)
        out[:, c0:c1] = q[:, c0:c1] * scales[:, g:g + 1]
    return out


# ---------- Engram metadata sidecar ----------

def build_engram_sidecar(indir: Path, text_cfg: dict) -> dict | None:
    raw_ids = text_cfg.get("engram_layer_ids") or []
    if not raw_ids:
        return None
    ids_1b = sorted(int(i) for i in raw_ids)
    n_gram = int(text_cfg["engram_max_ngram_size"])
    n_head = int(text_cfg["engram_n_head_per_ngram"])
    n_embed = int(text_cfg["engram_n_embed_per_ngram"])
    head_dim = n_embed // n_head
    raw_primes = text_cfg.get("engram_layer_head_vocab_sizes") or {}
    seed = int(text_cfg.get("engram_seed", 0))
    n_vocab = int(text_cfg["vocab_size"])

    vmap_path = indir / "engram_vocab_map.npz"
    if vmap_path.is_file():
        with np.load(vmap_path) as z:
            table = z["lookup_table"].astype(np.int64)
            meta = json.loads(bytes(z["metadata"]).decode("utf-8").rstrip("\x00"))
        compressed = int(meta["compressed_vocab_size"])
        token_map = [int(x) for x in table] + list(range(len(table), n_vocab))
    else:
        compressed = n_vocab
        token_map = list(range(n_vocab))

    pad_tok = int(text_cfg.get("engram_pad_id", 0))
    pad_id = token_map[pad_tok] if 0 <= pad_tok < len(token_map) else 0

    primes_out = []
    offsets_out = []
    mults_out = []
    num_embs = []
    base = 0
    bound = max(1, (np.iinfo(np.int64).max // compressed) // 2)
    for lid in ids_1b:
        groups = raw_primes.get(str(lid)) or raw_primes.get(lid)
        if groups is None:
            raise ValueError(f"engram_layer_head_vocab_sizes missing layer {lid}")
        layer_primes = [[int(p) for p in g] for g in groups]
        flat = [p for g in layer_primes for p in g]
        layer_offs = []
        for p in flat:
            layer_offs.append(base)
            base += p
        rng = np.random.default_rng(seed + ENGRAM_SEED_STRIDE * lid)
        mults = [str(int(m)) for m in (rng.integers(0, bound, size=n_gram) * 2 + 1)]
        primes_out.append(layer_primes)
        offsets_out.append(layer_offs)
        mults_out.append(mults)
        num_embs.append(sum(flat))

    return {
        "max_ngram_size": n_gram,
        "n_heads": n_head,
        "head_dim": head_dim,
        "pad_id": pad_id,
        "layer_ids": [i - 1 for i in ids_1b],
        "num_embeddings": num_embs,
        "primes": primes_out,
        "offsets": offsets_out,
        "multipliers": mults_out,
        "token_map": token_map,
    }


# ---------- tensor classification & conversion ----------

EXPERT_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DENSE_QUANT_SUFFIXES = (
    ".self_attn.q_a_proj.weight",
    ".self_attn.q_b_proj.weight",
    ".self_attn.kv_a_proj_with_mqa.weight",
    ".self_attn.o_proj.weight",
    ".self_attn.linear_gate.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
    ".mlp.shared_experts.gate_proj.weight",
    ".mlp.shared_experts.up_proj.weight",
    ".mlp.shared_experts.down_proj.weight",
    ".mlp.routed_expert_down_proj.weight",
    ".mlp.routed_expert_up_proj.weight",
)


def emit_f32(out: dict, name: str, arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    out[name] = ("F32", a.shape, a.tobytes())


def emit_bf16(out: dict, name: str, arr: np.ndarray):
    a = f32_to_bf16(arr)
    out[name] = ("BF16", a.shape, a.tobytes())


def emit_int4g(out: dict, name: str, arr: np.ndarray, gs: int):
    q4, sc = quant_int4_grouped(arr, gs)
    out[name] = ("U8", q4.shape, q4.tobytes())
    out[name + ".qs"] = ("F32", sc.shape, sc.tobytes())


def convert_checkpoint(indir: Path, outdir: Path, gs: int = 64, quant_dense: bool = False):
    cfg_path = indir / "config.json"
    if not cfg_path.is_file():
        sys.exit(f"missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    if tcfg.get("model_type") != "hy_v4_flash" and cfg.get("model_type") != "hy_v4_flash":
        sys.exit(f"expected model_type hy_v4_flash, got {cfg.get('model_type')!r}")

    n_layers = int(tcfg["num_hidden_layers"])
    hc = int(tcfg.get("hc_mult", 4))
    n_head = int(tcfg["num_attention_heads"])
    n_head_swa = int(tcfg.get("swa_num_attention_heads", n_head))
    swa_pat = tcfg.get("swa_pattern") or [
        1 if lt == "sliding_attention" else 0 for lt in tcfg.get("layer_types", [])
    ]
    qk_nope = int(tcfg["qk_nope_head_dim"])
    v_dim = int(tcfg["v_head_dim"])
    engram_1b = sorted(int(i) for i in (tcfg.get("engram_layer_ids") or []))
    engram_0b = [i - 1 for i in engram_1b]
    n_ehead = int(tcfg.get("engram_n_head_per_ngram", 8)) * (int(tcfg.get("engram_max_ngram_size", 3)) - 1)

    shards = sorted(indir.glob("*.safetensors"))
    if not shards:
        sys.exit(f"no .safetensors files in {indir}")

    outdir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        src = indir / fname
        if src.is_file():
            shutil.copy2(src, outdir / fname)

    sidecar = build_engram_sidecar(indir, tcfg)
    if sidecar is not None:
        (outdir / "hy4_engram.json").write_text(json.dumps(sidecar), encoding="utf-8")

    # Collect engram parts across shards so fused tensors are emitted once complete
    engram_buf: dict[int, dict[str, np.ndarray]] = {}
    engram_tables: dict[int, tuple[Path, int, dict]] = {}
    weight_map: dict[str, str] = {}
    shard_idx = 0

    def flush_shard(tensors: dict):
        nonlocal shard_idx
        if not tensors:
            return
        shard_idx += 1
        sname = f"model-{shard_idx:05d}.safetensors"
        write_safetensors(outdir / sname, tensors)
        for k in tensors:
            weight_map[k] = sname

    for spath in shards:
        header, data_start = read_safetensors_header(spath)
        out_tensors: dict[str, tuple[str, tuple, bytes]] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if name.startswith(("vit.", "model.mtp_layers.", "vision_tower.")):
                continue

            # Engram layer tensors
            if ".engram_layer." in name:
                m = LAYER_RE.match(name)
                if not m:
                    continue
                lid = int(m.group(1))
                tail = name.split(".engram_layer.", 1)[1]
                if tail == "multi_head_embedding.embedding.weight":
                    engram_tables[lid] = (spath, data_start, meta)
                    continue
                engram_buf.setdefault(lid, {})[tail] = read_tensor_f32(spath, data_start, meta)
                continue

            # Split kv_b_proj into absorbed k_b_proj and v_b_proj
            if name.endswith(".self_attn.kv_b_proj.weight"):
                m = LAYER_RE.match(name)
                lid = int(m.group(1))
                nh = n_head_swa if (lid < len(swa_pat) and swa_pat[lid]) else n_head
                arr = read_tensor_f32(spath, data_start, meta)
                kv_lora = arr.shape[1]
                kv_b = arr.reshape(nh, qk_nope + v_dim, kv_lora)
                k_b = np.transpose(kv_b[:, :qk_nope, :], (0, 2, 1))  # [nh, kv_lora, qk_nope]
                v_b = kv_b[:, qk_nope:, :]                           # [nh, v_dim, kv_lora]
                emit_bf16(out_tensors, f"model.layers.{lid}.self_attn.k_b_proj.weight", k_b)
                emit_bf16(out_tensors, f"model.layers.{lid}.self_attn.v_b_proj.weight", v_b)
                continue

            # Routed experts -> int4g64
            if EXPERT_RE.match(name):
                arr = read_tensor_f32(spath, data_start, meta)
                if arr.ndim == 2 and arr.shape[1] % 2 == 0:
                    emit_int4g(out_tensors, name, arr, gs)
                else:
                    emit_f32(out_tensors, name, arr)
                continue

            # Dense projections
            if quant_dense and name.endswith(DENSE_QUANT_SUFFIXES):
                arr = read_tensor_f32(spath, data_start, meta)
                if arr.ndim == 2 and arr.shape[1] % 2 == 0:
                    emit_int4g(out_tensors, name, arr, gs)
                else:
                    emit_f32(out_tensors, name, arr)
                continue

            # 1D norms, sinks, biases, iHC, router -> F32; 2D embeddings/weights -> BF16
            arr = read_tensor_f32(spath, data_start, meta)
            if arr.ndim == 1 or "hc_" in name or name.endswith((".mlp.gate.weight", ".bias", "ape")):
                emit_f32(out_tensors, name, arr)
            else:
                emit_bf16(out_tensors, name, arr)

        flush_shard(out_tensors)

    # Emit fused Engram layer tensors
    if engram_buf:
        efused: dict[str, tuple[str, tuple, bytes]] = {}
        for lid, buf in sorted(engram_buf.items()):
            kv_parts = [buf[f"key_projs.{c}.weight"] for c in range(hc)] + [buf["value_proj.weight"]]
            emit_bf16(efused, f"model.layers.{lid}.engram.kv.weight", np.concatenate(kv_parts, axis=0))
            kvb_parts = [buf[f"key_projs.{c}.bias"] for c in range(hc)] + [buf["value_proj.bias"]]
            emit_f32(efused, f"model.layers.{lid}.engram.kv_b.weight", np.stack(kvb_parts, axis=0))
            gate_parts = [buf[f"norm_key.{c}.weight"] * buf[f"norm_query.{c}.weight"] for c in range(hc)]
            emit_f32(efused, f"model.layers.{lid}.engram.gate.weight", np.stack(gate_parts, axis=0))
            ln_parts = [buf[f"lookup_per_head_norms.{c}.weight"] for c in range(n_ehead)]
            emit_f32(efused, f"model.layers.{lid}.engram.lookup_norm.weight", np.stack(ln_parts, axis=0))
            sc_parts = [buf[f"unified_per_hc_scales.{c}"] for c in range(hc)]
            emit_f32(efused, f"model.layers.{lid}.engram.hc_scale.weight", np.stack(sc_parts, axis=0))
            emit_f32(efused, f"model.layers.{lid}.engram.pre_gamma.weight", buf["unified_pre_gamma"])
        flush_shard(efused)

    # Stream-concatenate Engram embedding tables into their own shard without holding all in RAM
    if engram_tables:
        ordered = [engram_tables[lid] for lid in engram_0b if lid in engram_tables]
        if ordered:
            total_rows = sum(m["shape"][0] for _, _, m in ordered)
            cols = ordered[0][2]["shape"][1]
            dtype = ordered[0][2]["dtype"]
            _, esz = DTYPE_INFO[dtype]
            total_bytes = total_rows * cols * esz
            shard_idx += 1
            sname = f"model-{shard_idx:05d}.safetensors"
            header = {
                "__metadata__": {"format": "colibri-hy4-int4g64"},
                "engram.embed.weight": {
                    "dtype": dtype,
                    "shape": [total_rows, cols],
                    "data_offsets": [0, total_bytes],
                },
            }
            hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
            hbytes += b" " * ((-len(hbytes)) % 8)
            with open(outdir / sname, "wb") as fout:
                fout.write(struct.pack("<Q", len(hbytes)))
                fout.write(hbytes)
                for spath, dstart, meta in ordered:
                    off0, off1 = meta["data_offsets"]
                    rem = off1 - off0
                    with open(spath, "rb") as fin:
                        fin.seek(dstart + off0)
                        while rem > 0:
                            chunk = fin.read(min(rem, 16 * 1024 * 1024))
                            if not chunk:
                                raise IOError(f"short read on {spath}")
                            fout.write(chunk)
                            rem -= len(chunk)
            weight_map["engram.embed.weight"] = sname

    idx = {"metadata": {"format": "colibri-hy4-int4g64", "group_size": gs}, "weight_map": weight_map}
    (outdir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")
    print(f"[convert_hy4_flash_int4] wrote {shard_idx} shard(s) to {outdir} ({len(weight_map)} tensors, gs={gs})")


def selftest():
    rng = np.random.default_rng(42)
    w = rng.standard_normal((32, 128)).astype(np.float32) * 0.5
    q4, sc = quant_int4_grouped(w, gs=64)
    assert q4.shape == (32, 64) and q4.dtype == np.uint8
    assert sc.shape == (32, 2) and sc.dtype == np.float32
    rec = dequant_int4_grouped(q4, sc, 128, gs=64)
    cos = float(np.dot(w.ravel(), rec.ravel()) / (np.linalg.norm(w) * np.linalg.norm(rec)))
    assert cos > 0.99, f"unexpectedly low cosine {cos}"
    print(f"[convert_hy4_flash_int4] selftest OK (int4g64 cosine={cos:.5f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", type=Path)
    ap.add_argument("--outdir", type=Path)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--quant-dense", action="store_true", help="Also quantize dense projections to int4g64")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.indir or not args.outdir:
        ap.error("--indir and --outdir are required unless --selftest is given")
    convert_checkpoint(args.indir, args.outdir, gs=args.group_size, quant_dense=args.quant_dense)


if __name__ == "__main__":
    main()
