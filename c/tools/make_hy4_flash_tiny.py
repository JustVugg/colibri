#!/usr/bin/env python3
"""Generate tiny synthetic Tencent Hy4-Flash (hy_v4_flash) checkpoints in ALL 4 forms
for end-to-end oracle and protocol verification:
  1. f32/            -- exact F32 safetensors (for exact math verification, max_abs_err < 1e-4)
  2. int4g64/        -- Colibri native int4g64 safetensors (via convert_hy4_flash_int4.py)
  3. gguf_std/       -- Standard GGUF (Q4_K experts, Q8_0 dense, F16 embd/engram, F32 norms/iHC)
  4. gguf_angelslim/ -- AngelSlim GGUF (IQ2_XXS + NVFP4 + Q4_K experts, BF16 dense/embd), split in two
     parts like AngelSlim's files: part 2 holds only the Engram table as the GGUF table's plain type 43
     (F8_E4M3, one byte per value), which colibri's own type 43 (MXFP8) cannot hold

Also runs a pure-Python NumPy mathematical oracle following Tencent's reference
(transformers' modeling_hy_v4_flash.py) and writes
oracle_ref.json with exact F32 logits for the test prompt.
"""
import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
C_DIR = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))
import convert_hy4_flash_int4 as conv  # noqa: E402

# GGML type IDs
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_IQ2_XXS = 16
GGML_BF16 = 30
GGML_NVFP4 = 40
GGML_F8_E4M3_PLAIN = 43   # the GGUF type table's plain E4M3; colibri's 43 is MXFP8 (gguf.h tells them apart by size)

# GGUF metadata value types
GT_UINT32 = 4
GT_FLOAT32 = 6
GT_BOOL = 7
GT_STRING = 8
GT_ARRAY = 9
GT_UINT64 = 10
GT_INT32 = 5

MXFP4_VALS = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


# ---------- GGML block quantizers (exact match to ggml_quants.h) ----------

def quant_q8_0(w: np.ndarray) -> bytes:
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    nb = w.shape[0]
    amax = np.abs(w).max(axis=1)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    inv = np.where(df > 0, 1.0 / df, 0.0)
    qs = np.clip(np.rint(w * inv), -127, 127).astype(np.int8)
    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(nb, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quant_q4_k(w: np.ndarray) -> bytes:
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 256)
    nb = w.shape[0]
    out = bytearray(nb * 144)
    for b in range(nb):
        blk = w[b].reshape(8, 32)
        mins = np.minimum(blk.min(axis=1), 0.0)
        maxs = blk.max(axis=1)
        spans = maxs - mins
        scales_f = spans / 15.0
        mins_f = -mins  # >= 0

        d = float(np.float16(scales_f.max() / 63.0 if scales_f.max() > 0 else 0.0))
        dmin = float(np.float16(mins_f.max() / 63.0 if mins_f.max() > 0 else 0.0))
        sc_q = np.clip(np.rint(scales_f / d) if d > 0 else np.zeros(8), 0, 63).astype(np.uint8)
        mn_q = np.clip(np.rint(mins_f / dmin) if dmin > 0 else np.zeros(8), 0, 63).astype(np.uint8)

        # Pack 12-byte scales matching gq_scale_min_k4
        sc_bytes = bytearray(12)
        for g in range(4):
            sc_bytes[g] = (sc_q[g] & 0x3F) | ((sc_q[g + 4] & 0x30) << 2)
            sc_bytes[g + 4] = (mn_q[g] & 0x3F) | ((mn_q[g + 4] & 0x30) << 2)
            sc_bytes[g + 8] = (sc_q[g + 4] & 0x0F) | ((mn_q[g + 4] & 0x0F) << 4)

        qs = bytearray(128)
        for g in range(8):
            d1 = d * float(sc_q[g])
            m1 = dmin * float(mn_q[g])
            q = np.clip(np.rint((blk[g] + m1) / d1) if d1 > 0 else np.zeros(32), 0, 15).astype(np.uint8)
            base = (g >> 1) * 32
            if (g & 1) == 0:
                for j in range(32):
                    qs[base + j] = int(q[j])
            else:
                for j in range(32):
                    qs[base + j] |= int(q[j]) << 4

        off = b * 144
        out[off:off + 2] = np.float16(d).tobytes()
        out[off + 2:off + 4] = np.float16(dmin).tobytes()
        out[off + 4:off + 16] = sc_bytes
        out[off + 16:off + 144] = qs
    return bytes(out)


def _ue4m3_half_table():
    tbl = np.zeros(128, dtype=np.float32)
    for x in range(1, 127):
        e = (x >> 3) & 0xF
        m = x & 7
        if e == 0:
            tbl[x] = m / 1024.0
        else:
            tbl[x] = (1.0 + m / 8.0) * (2.0 ** (e - 8))
    return tbl


UE4M3_HALF = _ue4m3_half_table()


def quant_nvfp4(w: np.ndarray) -> bytes:
    """NVFP4 (ggml type 40): 64 floats -> 4 ue4m3_half scales + 32 nibble bytes."""
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 64)
    nb = w.shape[0]
    out = bytearray(nb * 36)
    pos_idx = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)
    neg_idx = np.array([8, 9, 10, 11, 12, 13, 14, 15], dtype=np.uint8)
    mag_vals = MXFP4_VALS[:8]  # [0, 1, 2, 3, 4, 6, 8, 12]
    for b in range(nb):
        blk = w[b].reshape(4, 16)
        off = b * 36
        for sb in range(4):
            sub = blk[sb]
            amax = float(np.abs(sub).max())
            target_d = amax / 12.0
            if target_d <= 0.0:
                s_code = 0
                d = 0.0
            else:
                s_code = int(np.argmin(np.abs(UE4M3_HALF[1:127] - target_d))) + 1
                d = float(UE4M3_HALF[s_code])
            out[off + sb] = s_code
            scaled = sub / d if d > 0.0 else np.zeros(16, dtype=np.float32)
            # Nearest FP4 code
            mags = np.abs(scaled)
            best_m = np.argmin(np.abs(mags[:, None] - mag_vals[None, :]), axis=1)
            codes = np.where(scaled < 0, neg_idx[best_m], pos_idx[best_m]).astype(np.uint8)
            for j in range(8):
                out[off + 4 + 8 * sb + j] = int(codes[j]) | (int(codes[8 + j]) << 4)
    return bytes(out)


def _e4m3_table() -> np.ndarray:
    """The 256 E4M3 values as ggml_quants.h's gq_e4m3 decodes them (NaN at 0x7F/0xFF)."""
    v = np.empty(256, dtype=np.float32)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        x = m / 8.0 * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
        v[b] = np.nan if (b & 127) == 127 else (-x if b & 128 else x)
    return v


def quant_f8_e4m3(w: np.ndarray) -> bytes:
    """Round to the nearest E4M3 value, one byte per value (no block scale)."""
    tab = _e4m3_table()
    codes = np.flatnonzero(~np.isnan(tab))
    flat = w.astype(np.float32).ravel()
    best = codes[np.argmin(np.abs(flat[:, None] - tab[codes][None, :]), axis=1)]
    return best.astype(np.uint8).tobytes()


def _load_iq2xxs_tables():
    txt = (C_DIR / "ggml_grids.h").read_text(encoding="utf-8")
    m_grid = re.search(r"GGML_IQ2XXS_GRID\[[^\]]*\]\s*=\s*\{([^}]+)\}", txt)
    m_sign = re.search(r"GGML_KSIGNS_IQ2XS\[[^\]]*\]\s*=\s*\{([^}]+)\}", txt)
    grid = np.array([int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", m_grid.group(1))], dtype=np.float32).reshape(256, 8)
    signs = np.array([int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", m_sign.group(1))], dtype=np.uint8)
    # Build sign bit matrix [128, 8] with +1/-1
    smat = np.ones((128, 8), dtype=np.float32)
    for k in range(128):
        for j in range(8):
            if (signs[k] >> j) & 1:
                smat[k, j] = -1.0
    return grid, signs, smat


_IQ2_CACHE = None


def quant_iq2_xxs(w: np.ndarray) -> bytes:
    """IQ2_XXS (ggml type 16): 256 floats -> 2B F16 d + 64B (8 x 32-elem sub-blocks)."""
    global _IQ2_CACHE
    if _IQ2_CACHE is None:
        _IQ2_CACHE = _load_iq2xxs_tables()
    grid, signs, smat = _IQ2_CACHE
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 256)
    nb = w.shape[0]
    out = bytearray(nb * 66)
    # Precompute grid norms for fast nearest search
    gnorms2 = (grid * grid).sum(axis=1)  # [256]
    for b in range(nb):
        blk = w[b].reshape(8, 4, 8)
        sub_max = np.abs(blk).max(axis=(1, 2))
        max_all = float(sub_max.max())
        # db = d * (0.5 + s) * 0.25, grid values in {8, 25, 43}, max s = 15 -> max db * 43 = d * 3.875 * 43
        d = float(np.float16(max_all / (3.875 * 43.0) if max_all > 0 else 0.0))
        off = b * 66
        out[off:off + 2] = np.float16(d).tobytes()
        for ib in range(8):
            sb = blk[ib]  # [4, 8]
            s_val = int(np.clip(np.rint((float(sub_max[ib]) / (d * 0.25 * 43.0) - 0.5)) if d > 0 else 0, 0, 15))
            db = d * (0.5 + s_val) * 0.25
            a0 = 0
            a1 = (s_val & 0xF) << 28
            for l in range(4):
                v = sb[l]  # [8]
                # Best sign index (parity-constrained 7-bit -> 8-bit)
                # Pick closest sign pattern by sum of |v| aligned
                dots_s = smat @ v  # [128]
                si = int(np.argmax(dots_s))
                signed_v = v * smat[si]  # mostly positive
                target = np.maximum(signed_v / db, 0.0) if db > 0 else np.zeros(8, dtype=np.float32)
                # Nearest grid row: min ||grid - target||^2 = gnorms2 - 2 * grid @ target
                gi = int(np.argmin(gnorms2 - 2.0 * (grid @ target)))
                a0 |= (gi & 0xFF) << (8 * l)
                a1 |= (si & 0x7F) << (7 * l)
            struct.pack_into("<II", out, off + 2 + 8 * ib, a0, a1)
    return bytes(out)


# ---------- Minimal GGUF v3 writer ----------

def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv(key: str, vtype: int, val) -> bytes:
    buf = _gguf_str(key) + struct.pack("<I", vtype)
    if vtype == GT_UINT32:
        return buf + struct.pack("<I", int(val))
    if vtype == GT_INT32:
        return buf + struct.pack("<i", int(val))
    if vtype == GT_UINT64:
        return buf + struct.pack("<Q", int(val))
    if vtype == GT_FLOAT32:
        return buf + struct.pack("<f", float(val))
    if vtype == GT_BOOL:
        return buf + struct.pack("<B", 1 if val else 0)
    if vtype == GT_STRING:
        return buf + _gguf_str(str(val))
    if vtype == GT_ARRAY:
        etype, items = val
        buf += struct.pack("<IQ", etype, len(items))
        for it in items:
            if etype == GT_UINT32:
                buf += struct.pack("<I", int(it))
            elif etype == GT_INT32:
                buf += struct.pack("<i", int(it))
            elif etype == GT_UINT64:
                buf += struct.pack("<Q", int(it))
            elif etype == GT_FLOAT32:
                buf += struct.pack("<f", float(it))
            elif etype == GT_BOOL:
                buf += struct.pack("<B", 1 if it else 0)
            elif etype == GT_STRING:
                buf += _gguf_str(str(it))
            else:
                raise ValueError(f"unsupported array etype {etype}")
        return buf
    raise ValueError(f"unsupported kv type {vtype}")


def write_gguf(path: Path, kvs: list[tuple], tensors: list[tuple[str, tuple, int, bytes]], align: int = 32):
    """tensors: list of (name, row_major_shape, ggml_type, raw_bytes)."""
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, v in kvs:
        header += _gguf_kv(k, vt, v)

    offset = 0
    for name, shape, gtype, raw in tensors:
        ne = list(reversed(shape))  # ggml ne[0] = innermost
        header += _gguf_str(name)
        header += struct.pack("<I", len(ne))
        for d in ne:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", int(gtype), int(offset))
        offset += len(raw)
        offset = (offset + align - 1) // align * align

    pad = (-len(header)) % align
    header += b"\x00" * pad

    with open(path, "wb") as f:
        f.write(header)
        for _, _, _, raw in tensors:
            f.write(raw)
            tpad = (-len(raw)) % align
            if tpad:
                f.write(b"\x00" * tpad)


# ---------- Pure-Python NumPy Oracle (Tencent's reference, modeling_hy_v4_flash.py) ----------

def np_rms_norm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    inv = np.float32(1.0 / math.sqrt(float(np.mean(x64 * x64)) + float(eps)))
    y = x * inv
    return y * w if w is not None else y


def np_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def np_silu(x):
    return x / (1.0 + np.exp(-x))


def np_rope_neox(x: np.ndarray, pos: int, theta: float) -> np.ndarray:
    d = x.shape[-1]
    half = d // 2
    j = np.arange(half, dtype=np.float32)
    ang = float(pos) / (theta ** (2.0 * j / d))
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    out = x.copy()
    a, b = x[..., 0::2], x[..., 1::2]
    out[..., 0::2] = a * c - b * s
    out[..., 1::2] = a * s + b * c
    return out


def run_oracle_f32(cfg: dict, sidecar: dict, weights: dict[str, np.ndarray], prompt_ids: list[int]) -> np.ndarray:
    tcfg = cfg["text_config"]
    D = tcfg["hidden_size"]
    L = tcfg["num_hidden_layers"]
    HC = tcfg["hc_mult"]
    eps = tcfg["rms_norm_eps"]
    hc_eps = tcfg["hc_eps"]
    hc_mag = tcfg["hc_magnitude"]
    q_lora = tcfg["q_lora_rank"]
    kv_lora = tcfg["kv_lora_rank"]
    qk_nope = tcfg["qk_nope_head_dim"]
    qk_rope = tcfg["qk_rope_head_dim"]
    qk_dim = qk_nope + qk_rope
    v_dim = tcfg["v_head_dim"]
    swa_pat = tcfg["swa_pattern"]
    win = tcfg["sliding_window"]
    n_head_sp = tcfg["num_attention_heads"]
    n_head_sw = tcfg["swa_num_attention_heads"]
    theta_sp = tcfg["rope_parameters"]["deepseek_sparse_attention"]["rope_theta"]
    theta_sw = tcfg["rope_parameters"]["sliding_attention"]["rope_theta"]
    k_dense = tcfg["first_k_dense_replace"]
    n_act = tcfg["num_experts_per_tok"]
    r_scale = tcfg["routed_scaling_factor"]
    limit = tcfg["swiglu_limit"]
    kpool = tcfg["compressed_indexer_compress_ratio"]
    idx_topk = tcfg["index_topk"]
    idx_nh = tcfg["index_n_heads"]
    idx_hd = tcfg["index_head_dim"]

    eng_layers = {lid: idx for idx, lid in enumerate(sidecar["layer_ids"])}
    eng_table = weights["engram.embed.weight"]
    ENGRAM_EPS = 1.1920929e-07

    kv_caches = [[] for _ in range(L)]
    idx_vgs = [[] for _ in range(L)]
    idx_pooled = [[] for _ in range(L)]

    logits = None
    for pos, tok in enumerate(prompt_ids):
        x_hc = np.tile(weights["model.embed_tokens.weight"][tok][None, :], (HC, 1)).astype(np.float32)

        for l in range(L):
            lp = f"model.layers.{l}."
            # Engram (the reference adds nothing where the token is the pad token)
            if l in eng_layers and prompt_ids[pos] != tcfg["engram_pad_id"]:
                e = eng_layers[l]
                n_gram = sidecar["max_ngram_size"]
                n_eh = sidecar["n_heads"]
                tmap = sidecar["token_map"]
                pad_id = sidecar["pad_id"]
                toks = []
                for s in range(n_gram):
                    p_idx = pos - s
                    if p_idx < 0:
                        toks.append(pad_id)
                    else:
                        toks.append(tmap[prompt_ids[p_idx]])
                mults = [int(m) for m in sidecar["multipliers"][e]]
                primes = [p for g in sidecar["primes"][e] for p in g]
                offs = sidecar["offsets"][e]
                rolling = (toks[0] * mults[0]) & 0xFFFFFFFFFFFFFFFF
                rows = []
                ln_w = weights[lp + "engram.lookup_norm.weight"]
                for o in range(1, n_gram):
                    rolling ^= (toks[o] * mults[o]) & 0xFFFFFFFFFFFFFFFF
                    for h in range(n_eh):
                        col = (o - 1) * n_eh + h
                        rid = (rolling % primes[col]) + offs[col]
                        rows.append(np_rms_norm(eng_table[rid], ln_w[col], ENGRAM_EPS))
                r_vec = np.concatenate(rows, axis=0)
                kv = (r_vec @ weights[lp + "engram.kv.weight"].T) + weights[lp + "engram.kv_b.weight"].reshape(-1)
                kv = kv.reshape(HC + 1, D)
                keys, val = kv[:HC], kv[HC]
                sig = np_rms_norm(val, weights[lp + "engram.pre_gamma.weight"], ENGRAM_EPS)
                egate_w = weights[lp + "engram.gate.weight"]
                hsc = weights[lp + "engram.hc_scale.weight"]
                for h in range(HC):
                    nx = np_rms_norm(x_hc[h], None, ENGRAM_EPS)
                    nk = np_rms_norm(keys[h], None, ENGRAM_EPS)
                    dot = float(np.sum(nx.astype(np.float64) * nk.astype(np.float64) * egate_w[h].astype(np.float64))) / math.sqrt(D)
                    mag = math.sqrt(max(abs(dot), 1e-6))
                    gate = float(np_sigmoid(-mag if dot < 0.0 else mag))
                    x_hc[h] = x_hc[h] + sig * (gate + hsc[h])

            # iHC pre (attn)
            flat_n = np_rms_norm(x_hc.reshape(-1), None, eps)
            mix = flat_n @ weights[lp + "hc_attn_fn"].T
            sc = weights[lp + "hc_attn_scale"]
            bs = weights[lp + "hc_attn_base"]
            pre = np_sigmoid(mix[:HC] * sc[0] + bs[:HC]) + hc_eps
            post = np_sigmoid(mix[HC:] * sc[1] + bs[HC:]) * hc_mag + hc_eps
            cur = np.sum(x_hc * pre[:, None], axis=0)
            cur = np_rms_norm(cur, weights[lp + "input_layernorm.weight"], eps)

            # Gated MLA + SWA / Compressed Indexer
            is_swa = bool(swa_pat[l])
            nh = n_head_sw if is_swa else n_head_sp
            theta = theta_sw if is_swa else theta_sp
            qr = np_rms_norm(cur @ weights[lp + "self_attn.q_a_proj.weight"].T,
                             weights[lp + "self_attn.q_a_layernorm.weight"], eps)
            q = (qr @ weights[lp + "self_attn.q_b_proj.weight"].T).reshape(nh, qk_dim)
            q_nope = q[:, :qk_nope]
            q_pe = np_rope_neox(q[:, qk_nope:], pos, theta)

            kv_a = cur @ weights[lp + "self_attn.kv_a_proj_with_mqa.weight"].T
            kv_cmpr = np_rms_norm(kv_a[:kv_lora], weights[lp + "self_attn.kv_a_layernorm.weight"], eps)
            k_pe = np_rope_neox(kv_a[kv_lora:], pos, theta)
            kv_caches[l].append(np.concatenate([kv_cmpr, k_pe], axis=0))

            wk_b = weights[lp + "self_attn.k_b_proj.weight"]  # [nh, kv_lora, qk_nope]
            wv_b = weights[lp + "self_attn.v_b_proj.weight"]  # [nh, v_dim, kv_lora]
            q_abs = np.einsum("hcd,hd->hc", wk_b, q_nope)

            if is_swa:
                att_ids = list(range(max(0, pos - win + 1), pos + 1))
            else:
                # Compressed DSA indexer
                iq = (qr @ weights[lp + "self_attn.compressed_indexer.query_projection.weight"].T).reshape(idx_nh, idx_hd)
                iq[:, idx_hd - qk_rope:] = np_rope_neox(iq[:, idx_hd - qk_rope:], pos, theta)
                ik = np_rms_norm(cur @ weights[lp + "self_attn.compressed_indexer.token_key_projection.weight"].T,
                                 weights[lp + "self_attn.compressed_indexer.token_key_norm.weight"], eps)
                iv = ik @ weights[lp + "self_attn.compressed_indexer.key_value_projection.weight"].T
                ig = ik @ weights[lp + "self_attn.compressed_indexer.key_gate_projection.weight"].T
                idx_vgs[l].append((iv, ig))
                if (pos + 1) % kpool == 0:
                    g = len(idx_pooled[l])
                    ape = weights[lp + "self_attn.compressed_indexer.intra_group_ape"]  # [kpool, idx_hd]
                    gs_mat = np.stack([idx_vgs[l][g * kpool + k][1] + ape[k] for k in range(kpool)], axis=0)
                    vs_mat = np.stack([idx_vgs[l][g * kpool + k][0] for k in range(kpool)], axis=0)
                    gs_mat = gs_mat - gs_mat.max(axis=0, keepdims=True)
                    probs = np.exp(gs_mat) / np.exp(gs_mat).sum(axis=0, keepdims=True)
                    pk = np.sum(probs * vs_mat, axis=0)
                    pk = np_rms_norm(pk, weights[lp + "self_attn.compressed_indexer.key_norm.weight"], eps)
                    pk[idx_hd - qk_rope:] = np_rope_neox(pk[idx_hd - qk_rope:], g * kpool, theta)
                    idx_pooled[l].append(pk)
                cur_g = pos // kpool
                n_hist = cur_g
                max_keep = idx_topk // kpool - 1
                if n_hist <= max_keep:
                    att_ids = list(range(pos + 1))
                else:
                    iw = (cur @ weights[lp + "self_attn.compressed_indexer.head_weight_projection.weight"].T) / math.sqrt(idx_hd * idx_nh)
                    p_scores = []
                    for g in range(n_hist):
                        pk = idx_pooled[l][g]
                        sc_g = float(np.sum(np.maximum(iq @ pk, 0.0) * iw))
                        p_scores.append((sc_g, g))
                    p_scores.sort(key=lambda x: (-x[0], x[1]))
                    kept_g = sorted(g for _, g in p_scores[:max_keep])
                    att_ids = [g * kpool + k for g in kept_g for k in range(kpool)]
                    att_ids.extend(range(cur_g * kpool, pos + 1))

            sinks = weights[lp + "self_attn.learnable_sink_param"]
            kq_scale = 1.0 / math.sqrt(qk_dim)
            attn_heads = []
            for h in range(nh):
                sc_h = np.array([
                    (float(np.dot(q_abs[h], kv_caches[l][t][:kv_lora])) +
                     float(np.dot(q_pe[h], kv_caches[l][t][kv_lora:]))) * kq_scale
                    for t in att_ids
                ], dtype=np.float32)
                lmax = max(float(sinks[h]), float(sc_h.max()))
                ex = np.exp(sc_h - lmax)
                denom = math.exp(float(sinks[h]) - lmax) + float(ex.sum())
                probs = ex / denom
                o_lat = np.sum([probs[i] * kv_caches[l][att_ids[i]][:kv_lora] for i in range(len(att_ids))], axis=0)
                attn_heads.append(o_lat @ wv_b[h].T)
            attn_flat = np.concatenate(attn_heads, axis=0)
            gate = np_sigmoid(cur @ weights[lp + "self_attn.linear_gate.weight"].T)
            attn_out = (attn_flat * gate) @ weights[lp + "self_attn.o_proj.weight"].T
            attn_out = np_rms_norm(attn_out, weights[lp + "post_proj_norm.weight"], eps)
            x_hc = x_hc + post[:, None] * attn_out[None, :]

            # iHC pre (ffn)
            flat_n = np_rms_norm(x_hc.reshape(-1), None, eps)
            mix = flat_n @ weights[lp + "hc_ffn_fn"].T
            sc = weights[lp + "hc_ffn_scale"]
            bs = weights[lp + "hc_ffn_base"]
            pre = np_sigmoid(mix[:HC] * sc[0] + bs[:HC]) + hc_eps
            post = np_sigmoid(mix[HC:] * sc[1] + bs[HC:]) * hc_mag + hc_eps
            cur = np.sum(x_hc * pre[:, None], axis=0)
            cur = np_rms_norm(cur, weights[lp + "post_attention_layernorm.weight"], eps)

            if l < k_dense:
                g = cur @ weights[lp + "mlp.gate_proj.weight"].T
                u = cur @ weights[lp + "mlp.up_proj.weight"].T
                ffn_out = (np_silu(g) * u) @ weights[lp + "mlp.down_proj.weight"].T
            else:
                rlogits = cur @ weights[lp + "mlp.gate.weight"].T
                rprobs = np_sigmoid(rlogits)
                sel = rprobs + weights[lp + "mlp.gate.e_score_correction_bias"]
                top_idx = np.argsort(-sel)[:n_act]
                tw = rprobs[top_idx]
                tw = tw / (tw.sum() + 1e-20) * r_scale
                rin = cur @ weights[lp + "mlp.routed_expert_down_proj.weight"].T
                acc = np.zeros_like(rin)
                for k_i, eid in enumerate(top_idx):
                    ep = lp + f"mlp.experts.{eid}."
                    g = np.minimum(rin @ weights[ep + "gate_proj.weight"].T, limit)
                    u = np.clip(rin @ weights[ep + "up_proj.weight"].T, -limit, limit)
                    acc += tw[k_i] * ((np_silu(g) * u) @ weights[ep + "down_proj.weight"].T)
                moe_out = acc @ weights[lp + "mlp.routed_expert_up_proj.weight"].T
                sg = cur @ weights[lp + "mlp.shared_experts.gate_proj.weight"].T
                su = cur @ weights[lp + "mlp.shared_experts.up_proj.weight"].T
                sh_out = (np_silu(sg) * su) @ weights[lp + "mlp.shared_experts.down_proj.weight"].T
                ffn_out = moe_out + sh_out

            ffn_out = np_rms_norm(ffn_out, weights[lp + "post_fc2_norm.weight"], eps)
            x_hc = x_hc + post[:, None] * ffn_out[None, :]

        if pos == len(prompt_ids) - 1:
            flat_n = np_rms_norm(x_hc.reshape(-1), None, eps)
            mix = flat_n @ weights["model.hc_head_fn"].T
            pre = np_sigmoid(mix * weights["model.hc_head_scale"][0] + weights["model.hc_head_base"]) + hc_eps
            h_final = np.sum(x_hc * pre[:, None], axis=0)
            h_final = np_rms_norm(h_final, weights["model.norm.weight"], eps)
            logits = h_final @ weights["lm_head.weight"].T
    return logits.astype(np.float32)


# ---------- Minimal tokenizer.json (byte-level ASCII + special tokens) ----------

def make_tiny_tokenizer(vocab_size: int) -> dict:
    vocab = {}
    for i in range(vocab_size):
        if i == 0:
            vocab["<bos>"] = 0
        elif i == 1:
            vocab["<eos>"] = 1
        elif i == 2:
            vocab["<pad>"] = 2
        elif 32 <= i < 127:
            vocab[chr(i)] = i
        else:
            vocab[f"<t{i}>"] = i
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<bos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<eos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "."}, "behavior": "Isolated", "invert": False},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }


def make_all(outdir: Path, seed: int = 2026):
    rng = np.random.default_rng(seed)
    V, D, L = 256, 256, 4
    HC = 4
    NH_SP, NH_SW = 2, 4
    Q_LORA, KV_LORA = 64, 64
    QK_NOPE, QK_ROPE, V_DIM = 48, 16, 64
    QK_DIM = QK_NOPE + QK_ROPE
    INTER, MOE_INTER, LATENT = 256, 256, 256
    N_EXP, TOP_K = 6, 2
    SWA_PAT = [0, 1, 0, 1]
    WIN = 4
    IDX_NH, IDX_HD, IDX_KPOOL, IDX_TOPK = 4, 64, 2, 4
    ENG_1B = [2, 4]
    ENG_PRIMES = {"2": [[31, 37], [41, 43]], "4": [[47, 53], [59, 61]]}
    ENG_HEAD_DIM = 64

    cfg = {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "text_config": {
            "architectures": ["HYV4FlashForCausalLM"],
            "model_type": "hy_v4_flash",
            "vocab_size": V,
            "hidden_size": D,
            "num_hidden_layers": L,
            "first_k_dense_replace": 1,
            "intermediate_size": INTER,
            "moe_intermediate_size": MOE_INTER,
            "num_attention_heads": NH_SP,
            "swa_num_attention_heads": NH_SW,
            "num_key_value_heads": NH_SP,
            "q_lora_rank": Q_LORA,
            "kv_lora_rank": KV_LORA,
            "qk_head_dim": QK_DIM,
            "qk_nope_head_dim": QK_NOPE,
            "qk_rope_head_dim": QK_ROPE,
            "v_head_dim": V_DIM,
            "swa_qk_head_dim": QK_DIM,
            "swa_qk_nope_head_dim": QK_NOPE,
            "swa_qk_rope_head_dim": QK_ROPE,
            "swa_v_head_dim": V_DIM,
            "sliding_window": WIN,
            "swa_pattern": SWA_PAT,
            "layer_types": ["sliding_attention" if s else "deepseek_sparse_attention" for s in SWA_PAT],
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 128,
            "rope_parameters": {
                "deepseek_sparse_attention": {"rope_type": "default", "rope_theta": 10000000.0},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            },
            "enable_ihc": True,
            "hc_mult": HC,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "gated_mla": True,
            "learnable_sink": True,
            "sandwich_norm": True,
            "use_mla": True,
            "n_routed_experts": N_EXP,
            "num_experts_per_tok": TOP_K,
            "n_shared_experts": 1,
            "routed_expert_hidden_size": LATENT,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": True,
            "moe_router_use_sigmoid": True,
            "moe_router_enable_expert_bias": True,
            "swiglu_limit": 10.0,
            "hidden_act": "silu",
            "tie_word_embeddings": False,
            "use_dsa": True,
            "use_compressed_indexer": True,
            "index_topk": IDX_TOPK,
            "index_n_heads": IDX_NH,
            "index_head_dim": IDX_HD,
            "compressed_indexer_compress_ratio": IDX_KPOOL,
            "compressed_indexer_group_topk": IDX_TOPK // IDX_KPOOL,
            "compressed_indexer_candidate_topk": IDX_TOPK,
            "compressed_indexer_select_tail": True,
            "engram_layer_ids": ENG_1B,
            "engram_max_ngram_size": 3,
            "engram_n_head_per_ngram": 2,
            "engram_n_embed_per_ngram": 2 * ENG_HEAD_DIM,
            "engram_pad_id": 2,
            "engram_seed": 0,
            "engram_layer_head_vocab_sizes": ENG_PRIMES,
            "bos_token_id": 0,
            "eos_token_id": 1,
        },
    }

    def rn(*shape, scale=0.04):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def rnorm(*shape):
        return (1.0 + rng.standard_normal(shape) * 0.05).astype(np.float32)

    weights: dict[str, np.ndarray] = {}
    weights["model.embed_tokens.weight"] = rn(V, D, scale=0.1)
    weights["model.norm.weight"] = rnorm(D)
    weights["lm_head.weight"] = rn(V, D, scale=0.1)
    # Give the synthetic model a realistic peaked next-token margin (like a trained checkpoint)
    weights["lm_head.weight"][164] *= 1.5
    weights["model.hc_head_fn"] = rn(HC, HC * D, scale=0.02)
    weights["model.hc_head_base"] = rn(HC, scale=0.1)
    weights["model.hc_head_scale"] = np.array([0.2], dtype=np.float32)

    # Engram sidecar & table
    sidecar = conv.build_engram_sidecar(outdir, cfg["text_config"])
    total_eng_rows = sum(sidecar["num_embeddings"])
    weights["engram.embed.weight"] = rn(total_eng_rows, ENG_HEAD_DIM, scale=0.08)

    for l in range(L):
        lp = f"model.layers.{l}."
        nh = NH_SW if SWA_PAT[l] else NH_SP
        weights[lp + "input_layernorm.weight"] = rnorm(D)
        weights[lp + "post_proj_norm.weight"] = rnorm(D)
        weights[lp + "post_attention_layernorm.weight"] = rnorm(D)
        weights[lp + "post_fc2_norm.weight"] = rnorm(D)
        weights[lp + "self_attn.learnable_sink_param"] = rn(nh, scale=0.2)

        weights[lp + "hc_attn_fn"] = rn(2 * HC, HC * D, scale=0.02)
        weights[lp + "hc_attn_base"] = rn(2 * HC, scale=0.1)
        weights[lp + "hc_attn_scale"] = np.array([0.2, 0.2], dtype=np.float32)
        weights[lp + "hc_ffn_fn"] = rn(2 * HC, HC * D, scale=0.02)
        weights[lp + "hc_ffn_base"] = rn(2 * HC, scale=0.1)
        weights[lp + "hc_ffn_scale"] = np.array([0.2, 0.2], dtype=np.float32)

        weights[lp + "self_attn.q_a_proj.weight"] = rn(Q_LORA, D)
        weights[lp + "self_attn.q_a_layernorm.weight"] = rnorm(Q_LORA)
        weights[lp + "self_attn.q_b_proj.weight"] = rn(nh * QK_DIM, Q_LORA)
        weights[lp + "self_attn.kv_a_proj_with_mqa.weight"] = rn(KV_LORA + QK_ROPE, D)
        weights[lp + "self_attn.kv_a_layernorm.weight"] = rnorm(KV_LORA)
        weights[lp + "self_attn.k_b_proj.weight"] = rn(nh, KV_LORA, QK_NOPE)
        weights[lp + "self_attn.v_b_proj.weight"] = rn(nh, V_DIM, KV_LORA)
        weights[lp + "self_attn.o_proj.weight"] = rn(D, nh * V_DIM)
        weights[lp + "self_attn.linear_gate.weight"] = rn(nh * V_DIM, D)

        if not SWA_PAT[l]:
            ip = lp + "self_attn.compressed_indexer."
            weights[ip + "token_key_projection.weight"] = rn(IDX_HD, D)
            weights[ip + "token_key_norm.weight"] = rnorm(IDX_HD)
            weights[ip + "key_value_projection.weight"] = rn(IDX_HD, IDX_HD)
            weights[ip + "key_gate_projection.weight"] = rn(IDX_HD, IDX_HD)
            weights[ip + "intra_group_ape"] = rn(IDX_KPOOL, IDX_HD, scale=0.05)
            weights[ip + "key_norm.weight"] = rnorm(IDX_HD)
            weights[ip + "query_projection.weight"] = rn(IDX_NH * IDX_HD, Q_LORA)
            weights[ip + "head_weight_projection.weight"] = rn(IDX_NH, D)

        if l in sidecar["layer_ids"]:
            n_cols = sidecar["n_heads"] * (sidecar["max_ngram_size"] - 1)
            weights[lp + "engram.kv.weight"] = rn((HC + 1) * D, n_cols * ENG_HEAD_DIM)
            weights[lp + "engram.kv_b.weight"] = rn(HC + 1, D, scale=0.02)
            weights[lp + "engram.gate.weight"] = rnorm(HC, D)
            weights[lp + "engram.lookup_norm.weight"] = rnorm(n_cols, ENG_HEAD_DIM)
            weights[lp + "engram.pre_gamma.weight"] = rnorm(D)
            weights[lp + "engram.hc_scale.weight"] = rn(HC, D, scale=0.02)

        if l == 0:
            weights[lp + "mlp.gate_proj.weight"] = rn(INTER, D)
            weights[lp + "mlp.up_proj.weight"] = rn(INTER, D)
            weights[lp + "mlp.down_proj.weight"] = rn(D, INTER)
        else:
            weights[lp + "mlp.gate.weight"] = rn(N_EXP, D, scale=0.1)
            weights[lp + "mlp.gate.e_score_correction_bias"] = rn(N_EXP, scale=0.05)
            weights[lp + "mlp.routed_expert_down_proj.weight"] = rn(LATENT, D)
            weights[lp + "mlp.routed_expert_up_proj.weight"] = rn(D, LATENT)
            weights[lp + "mlp.shared_experts.gate_proj.weight"] = rn(MOE_INTER, D)
            weights[lp + "mlp.shared_experts.up_proj.weight"] = rn(MOE_INTER, D)
            weights[lp + "mlp.shared_experts.down_proj.weight"] = rn(D, MOE_INTER)
            for e in range(N_EXP):
                ep = lp + f"mlp.experts.{e}."
                weights[ep + "gate_proj.weight"] = rn(MOE_INTER, LATENT)
                weights[ep + "up_proj.weight"] = rn(MOE_INTER, LATENT)
                weights[ep + "down_proj.weight"] = rn(LATENT, MOE_INTER)

    outdir.mkdir(parents=True, exist_ok=True)
    tok_json = make_tiny_tokenizer(V)

    # 1. Exact F32 safetensors
    f32_dir = outdir / "f32"
    f32_dir.mkdir(parents=True, exist_ok=True)
    (f32_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (f32_dir / "hy4_engram.json").write_text(json.dumps(sidecar), encoding="utf-8")
    (f32_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    st_f32 = {k: ("F32", v.shape, np.ascontiguousarray(v, dtype=np.float32).tobytes()) for k, v in weights.items()}
    conv.write_safetensors(f32_dir / "model.safetensors", st_f32)

    # 2. Native Colibri int4g64 safetensors (routed experts int4g64, dense BF16, norms/iHC F32)
    i4_dir = outdir / "int4g64"
    i4_dir.mkdir(parents=True, exist_ok=True)
    (i4_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (i4_dir / "hy4_engram.json").write_text(json.dumps(sidecar), encoding="utf-8")
    (i4_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    st_i4 = {}
    for k, v in weights.items():
        if conv.EXPERT_RE.match(k):
            conv.emit_int4g(st_i4, k, v, gs=64)
        elif v.ndim == 1 or "hc_" in k or k.endswith((".mlp.gate.weight", ".bias", "ape", "engram.kv_b.weight", "engram.gate.weight", "engram.lookup_norm.weight", "engram.hc_scale.weight", "engram.pre_gamma.weight")):
            conv.emit_f32(st_i4, k, v)
        else:
            conv.emit_bf16(st_i4, k, v)
    conv.write_safetensors(i4_dir / "model.safetensors", st_i4)

    # 3 & 4. Standard GGUF and AngelSlim GGUF
    def build_gguf_variant(gguf_path: Path, import_dir: Path, mode: str):
        p = "hy_v4_flash."
        flat_primes = [pr for lid in sidecar["primes"] for grp in lid for pr in grp]
        flat_offs = [o for lid in sidecar["offsets"] for o in lid]
        flat_mults = [int(m) for lid in sidecar["multipliers"] for m in lid]
        vocab_tokens = [""] * V
        for tstr, tid in tok_json["model"]["vocab"].items():
            vocab_tokens[tid] = tstr
        kvs = [
            ("general.architecture", GT_STRING, "hy_v4_flash"),
            ("general.name", GT_STRING, f"Hy4-Flash-Tiny-{mode}"),
            (p + "block_count", GT_UINT32, L),
            (p + "context_length", GT_UINT32, 128),
            (p + "embedding_length", GT_UINT32, D),
            (p + "leading_dense_block_count", GT_UINT32, 1),
            (p + "feed_forward_length", GT_UINT32, INTER),
            (p + "expert_feed_forward_length", GT_UINT32, MOE_INTER),
            (p + "expert_count", GT_UINT32, N_EXP),
            (p + "expert_used_count", GT_UINT32, TOP_K),
            (p + "expert_shared_count", GT_UINT32, 1),
            (p + "expert_latent_length", GT_UINT32, LATENT),
            (p + "expert_weights_scale", GT_FLOAT32, 2.5),
            (p + "expert_weights_norm", GT_BOOL, True),
            (p + "expert_gating_func", GT_UINT32, 2),
            (p + "swiglu_clamp_exp", GT_FLOAT32, 10.0),
            (p + "attention.head_count", GT_ARRAY, (GT_UINT32, [NH_SW if s else NH_SP for s in SWA_PAT])),
            (p + "attention.head_count_kv", GT_UINT32, 1),
            (p + "attention.q_lora_rank", GT_UINT32, Q_LORA),
            (p + "attention.kv_lora_rank", GT_UINT32, KV_LORA),
            (p + "attention.key_length_mla", GT_UINT32, QK_DIM),
            (p + "attention.value_length_mla", GT_UINT32, V_DIM),
            (p + "attention.layer_norm_rms_epsilon", GT_FLOAT32, 1e-5),
            (p + "attention.sliding_window", GT_UINT32, WIN),
            (p + "attention.sliding_window_pattern", GT_ARRAY, (GT_BOOL, [bool(s) for s in SWA_PAT])),
            (p + "rope.dimension_count", GT_UINT32, QK_ROPE),
            (p + "rope.freq_base", GT_FLOAT32, 10000000.0),
            (p + "rope.freq_base_swa", GT_FLOAT32, 10000.0),
            (p + "hyper_connection.count", GT_UINT32, HC),
            (p + "hyper_connection.epsilon", GT_FLOAT32, 1e-6),
            (p + "hyper_connection.magnitude", GT_FLOAT32, 2.0),
            (p + "attention.indexer.top_k", GT_UINT32, IDX_TOPK),
            (p + "attention.indexer.head_count", GT_UINT32, IDX_NH),
            (p + "attention.indexer.key_length", GT_UINT32, IDX_HD),
            (p + "attention.indexer.kpool", GT_UINT32, IDX_KPOOL),
            (p + "attention.indexer.kpool_select_tail", GT_BOOL, True),
            (p + "attention.indexer.types", GT_ARRAY, (GT_BOOL, [not bool(s) for s in SWA_PAT])),
            (p + "ple.layers", GT_ARRAY, (GT_UINT32, sidecar["layer_ids"])),
            (p + "ple.ngram_size", GT_UINT32, sidecar["max_ngram_size"]),
            (p + "ple.heads_per_ngram", GT_UINT32, sidecar["n_heads"]),
            (p + "embedding_length_per_layer_input", GT_UINT32, ENG_HEAD_DIM),
            (p + "ple.layer_multipliers", GT_ARRAY, (GT_UINT64, flat_mults)),
            (p + "ple.head_offsets", GT_ARRAY, (GT_UINT64, flat_offs)),
            (p + "ple.head_vocab_sizes", GT_ARRAY, (GT_UINT64, flat_primes)),
            (p + "engram.pad_token_id", GT_UINT32, 2),
            (p + "engram.token_map", GT_ARRAY, (GT_INT32, sidecar["token_map"])),
            ("tokenizer.ggml.model", GT_STRING, "gpt2"),
            ("tokenizer.ggml.tokens", GT_ARRAY, (GT_STRING, vocab_tokens)),
            ("tokenizer.ggml.merges", GT_ARRAY, (GT_STRING, [])),
            ("tokenizer.ggml.bos_token_id", GT_UINT32, 0),
            ("tokenizer.ggml.eos_token_id", GT_UINT32, 1),
        ]

        def enc(arr: np.ndarray, gtype: int) -> tuple[int, bytes]:
            if gtype == GGML_F32:
                return GGML_F32, np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            if gtype == GGML_F16:
                return GGML_F16, np.ascontiguousarray(arr, dtype=np.float16).tobytes()
            if gtype == GGML_BF16:
                return GGML_BF16, conv.f32_to_bf16(arr).tobytes()
            if gtype == GGML_Q8_0:
                return GGML_Q8_0, quant_q8_0(arr)
            if gtype == GGML_Q4_K:
                return GGML_Q4_K, quant_q4_k(arr)
            if gtype == GGML_NVFP4:
                return GGML_NVFP4, quant_nvfp4(arr)
            if gtype == GGML_IQ2_XXS:
                return GGML_IQ2_XXS, quant_iq2_xxs(arr)
            if gtype == GGML_F8_E4M3_PLAIN:
                return GGML_F8_E4M3_PLAIN, quant_f8_e4m3(arr)
            raise ValueError(gtype)

        dense_t = GGML_Q8_0 if mode == "std" else GGML_BF16
        emb_t = GGML_F16 if mode == "std" else GGML_BF16

        gt = []
        def add(name, arr, gtype):
            t, b = enc(arr, gtype)
            gt.append((name, arr.shape, t, b))

        add("token_embd.weight", weights["model.embed_tokens.weight"], emb_t)
        add("output_norm.weight", weights["model.norm.weight"], GGML_F32)
        add("output.weight", weights["lm_head.weight"], dense_t)
        add("output_hc_fn.weight", weights["model.hc_head_fn"], GGML_F32)
        add("output_hc_base.weight", weights["model.hc_head_base"], GGML_F32)
        add("output_hc_scale.weight", weights["model.hc_head_scale"], GGML_F32)
        if mode == "std":
            add("per_layer_token_embd.weight", weights["engram.embed.weight"], emb_t)

        for l in range(L):
            lp = f"model.layers.{l}."
            bp = f"blk.{l}."
            add(bp + "attn_norm.weight", weights[lp + "input_layernorm.weight"], GGML_F32)
            add(bp + "attn_post_norm.weight", weights[lp + "post_proj_norm.weight"], GGML_F32)
            add(bp + "ffn_norm.weight", weights[lp + "post_attention_layernorm.weight"], GGML_F32)
            add(bp + "ffn_post_norm.weight", weights[lp + "post_fc2_norm.weight"], GGML_F32)
            add(bp + "attn_sinks.weight", weights[lp + "self_attn.learnable_sink_param"], GGML_F32)
            add(bp + "hc_attn_fn.weight", weights[lp + "hc_attn_fn"], GGML_F32)
            add(bp + "hc_attn_base.weight", weights[lp + "hc_attn_base"], GGML_F32)
            add(bp + "hc_attn_scale.weight", weights[lp + "hc_attn_scale"], GGML_F32)
            add(bp + "hc_ffn_fn.weight", weights[lp + "hc_ffn_fn"], GGML_F32)
            add(bp + "hc_ffn_base.weight", weights[lp + "hc_ffn_base"], GGML_F32)
            add(bp + "hc_ffn_scale.weight", weights[lp + "hc_ffn_scale"], GGML_F32)

            add(bp + "attn_q_a.weight", weights[lp + "self_attn.q_a_proj.weight"], dense_t)
            add(bp + "attn_q_a_norm.weight", weights[lp + "self_attn.q_a_layernorm.weight"], GGML_F32)
            add(bp + "attn_q_b.weight", weights[lp + "self_attn.q_b_proj.weight"], dense_t)
            add(bp + "attn_kv_a_mqa.weight", weights[lp + "self_attn.kv_a_proj_with_mqa.weight"], dense_t)
            add(bp + "attn_kv_a_norm.weight", weights[lp + "self_attn.kv_a_layernorm.weight"], GGML_F32)
            add(bp + "attn_k_b.weight", weights[lp + "self_attn.k_b_proj.weight"], GGML_F16 if mode == "std" else GGML_BF16)
            add(bp + "attn_v_b.weight", weights[lp + "self_attn.v_b_proj.weight"], GGML_F16 if mode == "std" else GGML_BF16)
            add(bp + "attn_output.weight", weights[lp + "self_attn.o_proj.weight"], dense_t)
            add(bp + "attn_gate.weight", weights[lp + "self_attn.linear_gate.weight"], dense_t)

            if not SWA_PAT[l]:
                ip = lp + "self_attn.compressed_indexer."
                add(bp + "indexer.attn_k.weight", weights[ip + "token_key_projection.weight"], dense_t)
                add(bp + "indexer.k_norm.weight", weights[ip + "token_key_norm.weight"], GGML_F32)
                add(bp + "indexer_compressor_kv.weight", weights[ip + "key_value_projection.weight"], dense_t)
                add(bp + "indexer_compressor_gate.weight", weights[ip + "key_gate_projection.weight"], dense_t)
                add(bp + "indexer_compressor_ape.weight", weights[ip + "intra_group_ape"], GGML_F32)
                add(bp + "indexer_compressor_norm.weight", weights[ip + "key_norm.weight"], GGML_F32)
                add(bp + "indexer.attn_q_b.weight", weights[ip + "query_projection.weight"], dense_t)
                add(bp + "indexer.proj.weight", weights[ip + "head_weight_projection.weight"], dense_t)

            if l in sidecar["layer_ids"]:
                add(bp + "engram_kv.weight", weights[lp + "engram.kv.weight"], dense_t)
                add(bp + "engram_kv_b.weight", weights[lp + "engram.kv_b.weight"], GGML_F32)
                add(bp + "engram_gate.weight", weights[lp + "engram.gate.weight"], GGML_F32)
                add(bp + "engram_lookup_norm.weight", weights[lp + "engram.lookup_norm.weight"], GGML_F32)
                add(bp + "engram_pre_gamma.weight", weights[lp + "engram.pre_gamma.weight"], GGML_F32)
                add(bp + "engram_hc_scale.weight", weights[lp + "engram.hc_scale.weight"], GGML_F32)

            if l == 0:
                add(bp + "ffn_gate.weight", weights[lp + "mlp.gate_proj.weight"], dense_t)
                add(bp + "ffn_up.weight", weights[lp + "mlp.up_proj.weight"], dense_t)
                add(bp + "ffn_down.weight", weights[lp + "mlp.down_proj.weight"], dense_t)
            else:
                add(bp + "ffn_gate_inp.weight", weights[lp + "mlp.gate.weight"], GGML_F32)
                add(bp + "exp_probs_b.bias", weights[lp + "mlp.gate.e_score_correction_bias"], GGML_F32)
                add(bp + "ffn_routed_down.weight", weights[lp + "mlp.routed_expert_down_proj.weight"], dense_t)
                add(bp + "ffn_routed_up.weight", weights[lp + "mlp.routed_expert_up_proj.weight"], dense_t)
                add(bp + "ffn_gate_shexp.weight", weights[lp + "mlp.shared_experts.gate_proj.weight"], dense_t)
                add(bp + "ffn_up_shexp.weight", weights[lp + "mlp.shared_experts.up_proj.weight"], dense_t)
                add(bp + "ffn_down_shexp.weight", weights[lp + "mlp.shared_experts.down_proj.weight"], dense_t)

                g_stack = np.stack([weights[lp + f"mlp.experts.{e}.gate_proj.weight"] for e in range(N_EXP)], axis=0)
                u_stack = np.stack([weights[lp + f"mlp.experts.{e}.up_proj.weight"] for e in range(N_EXP)], axis=0)
                d_stack = np.stack([weights[lp + f"mlp.experts.{e}.down_proj.weight"] for e in range(N_EXP)], axis=0)
                if mode == "std":
                    add(bp + "ffn_gate_exps.weight", g_stack, GGML_Q4_K)
                    add(bp + "ffn_up_exps.weight", u_stack, GGML_Q4_K)
                    add(bp + "ffn_down_exps.weight", d_stack, GGML_Q4_K)
                else:
                    # AngelSlim hybrid: IQ2_XXS (IQ2_AH) on layer 1, NVFP4 (SPARK-4Bit) on layers 2..3, Q4_K down
                    gu_t = GGML_IQ2_XXS if l == 1 else GGML_NVFP4
                    add(bp + "ffn_gate_exps.weight", g_stack, gu_t)
                    add(bp + "ffn_up_exps.weight", u_stack, gu_t)
                    add(bp + "ffn_down_exps.weight", d_stack, GGML_Q4_K)

        if mode == "std":
            write_gguf(gguf_path, kvs, gt)
        else:
            # AngelSlim's layout: part 2 is the Engram table alone, ending the file with no padding
            # (numel is a multiple of 32), stored as the GGUF table's plain type 43 at one byte per value
            t, b = enc(weights["engram.embed.weight"], GGML_F8_E4M3_PLAIN)
            write_gguf(gguf_path.with_name(gguf_path.stem + "-00001-of-00002.gguf"), kvs, gt)
            write_gguf(gguf_path.with_name(gguf_path.stem + "-00002-of-00002.gguf"), [],
                       [("per_layer_token_embd.weight", weights["engram.embed.weight"].shape, t, b)])
            gguf_path = gguf_path.with_name(gguf_path.stem + "-00001-of-00002.gguf")
        subprocess.run(
            [sys.executable, str(TOOLS_DIR / "gguf_import.py"), str(gguf_path), str(import_dir), "--mode", "link"],
            check=True,
        )

    build_gguf_variant(outdir / "hy4_tiny_std.gguf", outdir / "gguf_std", "std")
    build_gguf_variant(outdir / "hy4_tiny_angelslim.gguf", outdir / "gguf_angelslim", "angelslim")

    # Run pure-Python NumPy oracle on a 10-token prompt (exercises SWA wrap + compressed indexer pruning + Engram + LatentMoE)
    prompt_ids = [0, 72, 101, 108, 108, 111, 32, 72, 121, 52]
    oracle_logits = run_oracle_f32(cfg, sidecar, weights, prompt_ids)
    ref = {
        "prompt_ids": prompt_ids,
        "argmax": int(np.argmax(oracle_logits)),
        "logits": [float(x) for x in oracle_logits],
    }
    (outdir / "oracle_ref.json").write_text(json.dumps(ref), encoding="utf-8")
    print(f"[make_hy4_flash_tiny] generated all 4 checkpoints in {outdir} (oracle argmax={ref['argmax']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    make_all(args.output, seed=args.seed)


if __name__ == "__main__":
    main()
