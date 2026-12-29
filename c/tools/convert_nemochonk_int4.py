#!/usr/bin/env python3
"""Convert Mistral's NemoChonk (Mistral 5 Nano: GDP mixers, sparse MQA, a wide residual, MXFP4 experts)
consolidated safetensors into a Colibri int4g64 snapshot readable by nemochonk.c.

  - Routed experts (experts.<e>.w1 / w2, MXFP4: U8 weight + U8 e8m0 weight_scale): copied as they are.
  - Every other linear weight: int4g64 (packed U8 [O, I/2], low nibble = even column, offset +8, plus
    <name>.qs F32 [O, I/64]), as quant.h's matmul_i4_grouped reads it. A weight with a qscale_weight
    goes first through e4m3 at that scale, the values vLLM serves (e4m3(W / s) * s).
  - The output head: int8, one scale a row (<name> I8 [O, I] + <name>.qs F32 [O, 1]): the logits are read
    in fp32 and an int4 head moves them most.
  - The router (gate.weight), w_decay, w_beta, the indexer's weights_proj, norms, conv taps, decay
    parameters, read / write / retention logits, router biases, tok_embeddings: the file's bytes (BF16 or
    F32). The engine widens them to f32 and computes there (an f32 copy holds the same values at twice
    the size).
  - The vision encoder and its adapter: mmproj.gguf beside the snapshot (tools/ml4_mmproj.py's writer: the
    same Pixtral tower as Mistral Large 4's, its adapter's GELU the tanh one), with preprocessor_config.json.
  - tekken.json -> tokenizer.json (a rank BPE: no merges, the ids after the special tokens), read by tok.h.

Usage:
  python3 tools/convert_nemochonk_int4.py --indir HF_DIR --outdir OUT_DIR [--shard-gb 5]
  python3 tools/convert_nemochonk_int4.py --indir HF_DIR --outdir OUT_DIR --vision-only   (a snapshot made before)
  python3 tools/convert_nemochonk_int4.py --selftest
"""
import argparse
import base64
import json
import os
import shutil
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:   # --config-only writes JSON and needs none of it
    np = None

GS = 64
SKIP_PREFIX = ("vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.")
F32_WEIGHTS = (".gate.weight", ".w_decay.weight", ".w_beta.weight", ".weights_proj.weight")   # whole names: wo_gate is a product
ST_NP = {"F32": np.float32, "BF16": np.uint16, "U8": np.uint8, "I8": np.int8, "F16": np.float16} if np else {}


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(f):
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)


def e4m3_round(v):
    """Round float32 values to float8 e4m3fn (saturating at +-448, round to nearest even)."""
    v = np.clip(v, -448.0, 448.0).astype(np.float32)
    a = np.abs(v)
    e = np.floor(np.log2(np.maximum(a, 2.0 ** -9)))
    e = np.maximum(e, -6.0)                      # below 2^-6 the subnormals' step 2^-9
    step = np.exp2(e - 3.0).astype(np.float32)
    return (np.rint(v / step) * step).astype(np.float32)


def quant_int4_grouped(w, gs=GS):
    w = np.ascontiguousarray(w, dtype=np.float32)
    O, I = w.shape
    assert I % 2 == 0 and I % gs == 0, (O, I)
    g = w.reshape(O, I // gs, gs)
    s = np.abs(g).max(axis=2) / 7.0
    s = np.where(s < 1e-8, 1e-8, s).astype(np.float32)
    q = np.clip(np.rint(g / s[:, :, None]), -8, 7).astype(np.int8).reshape(O, I)
    lo = (q[:, 0::2] + 8).astype(np.uint8)
    hi = (q[:, 1::2] + 8).astype(np.uint8)
    return np.ascontiguousarray(lo | (hi << 4)), np.ascontiguousarray(s)


def quant_int8_rows(w):
    w = np.ascontiguousarray(w, dtype=np.float32)
    s = np.abs(w).max(axis=1, keepdims=True) / 127.0
    s = np.where(s < 1e-12, 1e-12, s).astype(np.float32)
    return np.clip(np.rint(w / s), -127, 127).astype(np.int8), s


def dequant_int4_grouped(q4, s, gs=GS):
    O = q4.shape[0]
    q = np.empty((O, q4.shape[1] * 2), np.float32)
    q[:, 0::2] = (q4 & 15).astype(np.float32) - 8
    q[:, 1::2] = (q4 >> 4).astype(np.float32) - 8
    return (q.reshape(O, -1, gs) * s[:, :, None]).reshape(O, -1)


class Src:
    def __init__(self, indir):
        self.dir = Path(indir)
        idx = json.load(open(self.dir / "consolidated.safetensors.index.json", encoding="utf-8"))["weight_map"]
        self.meta = {}
        for f in sorted(set(idx.values())):
            with open(self.dir / f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            for k, m in h.items():
                self.meta[k] = (self.dir / f, 8 + n, m)

    def raw(self, name):
        path, base, m = self.meta[name]
        o0, o1 = m["data_offsets"]
        with open(path, "rb") as fh:
            fh.seek(base + o0)
            b = fh.read(o1 - o0)
        return np.frombuffer(b, dtype=ST_NP[m["dtype"]]).reshape(m["shape"])

    def f32(self, name):
        _, _, m = self.meta[name]
        a = self.raw(name)
        return bf16_to_f32(a) if m["dtype"] == "BF16" else a.astype(np.float32)

    def weight(self, base):   # a linear weight in f32, through e4m3 when it has a qscale_weight
        w = self.f32(base + ".weight")
        qn = base + ".qscale_weight"
        if qn in self.meta:
            s = self.f32(qn)
            m, n = s.shape
            bm, bn = w.shape[0] // m, w.shape[1] // n
            x = w.reshape(m, bm, n, bn) / s.reshape(m, 1, n, 1)
            w = (e4m3_round(x) * s.reshape(m, 1, n, 1)).reshape(w.shape)
        return w


def plan(src):
    """[(out_name, dtype, shape, producer)]: what goes into the snapshot, sizes known before any data."""
    out = []
    for k in sorted(src.meta):
        if k.startswith(SKIP_PREFIX) or k.endswith(".qscale_weight"):
            continue
        _, _, m = src.meta[k]
        shp = list(m["shape"])
        if ".experts." in k:   # MXFP4 as it is
            out.append((k, m["dtype"], shp, ("raw", k)))
        elif k == "tok_embeddings.weight":   # a row read a token: the file's bf16
            out.append((k, m["dtype"], shp, ("raw", k)))
        elif k == "output.weight":
            out.append((k, "I8", shp, ("q8", k[:-len(".weight")])))
            out.append((k + ".qs", "F32", [shp[0], 1], ("qs", k[:-len(".weight")])))
        elif k.endswith(".weight") and len(shp) == 2 and not k.endswith(F32_WEIGHTS) and shp[1] % GS == 0 \
                and not k.endswith("conv1d.weight"):
            base = k[:-len(".weight")]
            out.append((k, "U8", [shp[0], shp[1] // 2], ("q4", base)))
            out.append((k + ".qs", "F32", [shp[0], shp[1] // GS], ("qs", base)))
        else:
            out.append((k, m["dtype"], shp, ("raw", k)))
    return out


ESZ = {"F32": 4, "BF16": 2, "U8": 1, "I8": 1}


def nbytes(dtype, shape):
    n = ESZ[dtype]
    for d in shape:
        n *= d
    return n


def convert(indir, outdir, shard_gb):
    src = Src(indir)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    items = plan(src)
    shards, cur, cur_b = [], [], 0
    lim = int(shard_gb * (1 << 30))
    for it in items:   # a weight and its .qs stay in one shard
        b = nbytes(it[1], it[2])
        if cur and cur_b + b > lim and not it[0].endswith(".qs"):
            shards.append(cur)
            cur, cur_b = [], 0
        cur.append(it)
        cur_b += b
    if cur:
        shards.append(cur)
    q4cache = {}
    wmap = {}
    total = len(shards)
    for si, sh in enumerate(shards):
        fname = f"model-{si + 1:05d}-of-{total:05d}.safetensors"
        header = {"__metadata__": {"format": "colibri-nemochonk-int4g64"}}
        # the groups (a weight and its .qs, or one tensor) whose sizes are all multiples of 16 first, after a data
        # start the header's padding puts at 16: every one of them, the experts' matrices and scales among them,
        # at an offset a multiple of 16 (a card that reads the mapping in place loads them 16 bytes at a time);
        # the others after, no holes between tensors
        groups = []
        for it in sh:
            if it[0].endswith(".qs") and groups:
                groups[-1].append(it)
            else:
                groups.append([it])
        groups.sort(key=lambda g: any(nbytes(t[1], t[2]) % 16 for t in g))   # stable: the plan's order otherwise
        sh = [t for g in groups for t in g]
        off = 0
        for name, dt, shp, _ in sh:
            n = nbytes(dt, shp)
            header[name] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + n]}
            off += n
            wmap[name] = fname
        hb = json.dumps(header, separators=(",", ":")).encode()
        hb += b" " * ((-(8 + len(hb))) % 16)   # the data from a multiple of 16
        tmp = out / (fname + ".part")
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for name, dt, shp, (kind, key) in sh:
                if kind == "raw":
                    a = src.raw(key)
                elif kind == "f32":
                    a = src.f32(key)
                elif kind == "q8":
                    q4cache[key] = quant_int8_rows(src.weight(key))
                    a = q4cache[key][0]
                elif kind == "q4":
                    q4cache[key] = quant_int4_grouped(src.weight(key))
                    a = q4cache[key][0]
                else:
                    a = q4cache.pop(key)[1]
                b = np.ascontiguousarray(a).tobytes()
                assert len(b) == nbytes(dt, shp), (name, len(b), dt, shp)
                f.write(b)
        os.replace(tmp, out / fname)
        print(f"[{si + 1}/{total}] {fname} {off / 2**30:.2f} GiB", flush=True)
    json.dump({"weight_map": wmap}, open(out / "model.safetensors.index.json", "w", encoding="utf-8"))
    shutil.copy(Path(indir) / "params.json", out / "params.json")
    write_config(out)
    tekken_to_tokenizer_json(Path(indir) / "tekken.json", out / "tokenizer.json")
    write_vision(indir, out)
    print("done:", out)


def vision_config(params):
    """(config, processor, extra rows) for ml4_mmproj.write from params.json's vision_encoder, None without
    one. The release's processor is mistral_common's: CLIP's mean and std, the longest side 1540."""
    vc = params.get("vision_encoder")
    if not vc:
        return None
    if vc.get("adapter_bias") or vc.get("mm_projector_id", "patch_merge") != "patch_merge" or \
            not vc.get("add_pre_mm_projector_layer_norm", True):
        sys.exit(f"convert_nemochonk_int4: a vision encoder this converter does not know: {vc}")
    side = int(vc.get("max_image_size", vc.get("image_size", 1540)))
    config = {"vision_config": {"num_hidden_layers": int(vc["num_hidden_layers"]), "hidden_size": int(vc["hidden_size"]),
                                "intermediate_size": int(vc["intermediate_size"]),
                                "num_attention_heads": int(vc["num_attention_heads"]),
                                "patch_size": int(vc["patch_size"]), "image_size": side,
                                "layer_norm_eps": float(params.get("norm_eps", 1e-5)),
                                "rope_theta": float(vc.get("rope_theta", 10000.0)), "hidden_act": "silu"},
              "spatial_merge_size": int(vc.get("spatial_merge_size", 2))}
    processor = {"image_processor": {"size": {"longest_edge": side}}}
    extra = [("clip.projector.gelu_tanh", 7, bool(vc.get("projector_gelu_tanh_approximate", False)))]
    return config, processor, extra


def write_vision(indir, out):
    """The release's tower as out/mmproj.gguf (BF16 matrices, the norms, patch kernel and merger F32) and
    out/preprocessor_config.json; nothing without a vision_encoder in params.json."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ml4_mmproj
    got = vision_config(json.load(open(Path(indir) / "params.json", encoding="utf-8")))
    if got is None:
        print("no vision encoder in params.json: no mmproj written")
        return False
    config, processor, extra = got
    tensors = {}
    for f in sorted(Path(indir).glob("consolidated*.safetensors")):
        tensors.update(ml4_mmproj.st_tower(f))
    n, size = ml4_mmproj.write(Path(out) / "mmproj.gguf", tensors, config, processor,
                               name="NemoChonk vision tower", extra=extra)
    ml4_mmproj.preprocessor(out, config, processor)
    print(f"vision tower: mmproj.gguf, {n} tensors, {size / 1e9:.2f} GB", flush=True)
    return True


def engine_config(params):
    """The config.json coli reads to know the family (model_type) and plan the machine; the
    engine reads params.json. The release has none: Mistral's own format, as Mistral Large 4's
    (convert_fp8_to_int4.py ml4_engine_config writes its config.json the same way)."""
    moe, dsa, gdp = params["moe"], params["dsa"], params["gdp"]
    pattern = params["hybrid_layer_pattern"]
    mixers = [c for c in pattern if c in "M*"]
    return {
        "architectures": ["NemoChonkForCausalLM"], "model_type": "nemochonk",
        "hidden_size": int(params["dim"]), "num_hidden_layers": len(mixers),
        "num_attention_layers": mixers.count("*"), "num_moe_layers": pattern.count("E"),
        "num_attention_heads": int(params["n_heads"]), "num_key_value_heads": int(params["n_kv_heads"]),
        "head_dim": int(params["head_dim"]), "vocab_size": int(params["vocab_size"]),
        "max_position_embeddings": int(params.get("max_position_embeddings", 1048576)),
        "n_routed_experts": int(moe["num_experts"]), "num_experts_per_tok": int(moe["num_experts_per_tok"]),
        "moe_intermediate_size": int(moe["expert_hidden_dim"]), "moe_latent_size": int(moe["expert_latent_dim"]),
        "index_head_dim": int(dsa["head_dim"]), "index_topk": int(dsa["topk"]),
        "linear_num_heads": int(gdp["n_v_heads"]), "linear_key_head_dim": int(gdp["qk_head_dim"]),
        "linear_value_head_dim": int(gdp["v_head_dim"]),
        "num_nextn_predict_layers": int((params.get("mtp") or {}).get("n_layers", 0)),
    }


def write_config(out):
    out = Path(out)
    cfg = engine_config(json.load(open(out / "params.json", encoding="utf-8")))
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    return cfg


BYTE2STR = None


def byte_level(b):
    global BYTE2STR
    if BYTE2STR is None:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for c in range(256):
            if c not in bs:
                bs.append(c)
                cs.append(256 + n)
                n += 1
        BYTE2STR = {b_: chr(c) for b_, c in zip(bs, cs)}
    return "".join(BYTE2STR[x] for x in b)


def tekken_to_tokenizer_json(src, dst):
    tk = json.load(open(src, encoding="utf-8"))
    cfg = tk["config"]
    nsp = cfg["default_num_special_tokens"]
    nv = cfg["default_vocab_size"] - nsp
    vocab = {}
    for r, v in enumerate(tk["vocab"][:nv]):
        vocab[byte_level(base64.b64decode(v["token_bytes"]))] = r + nsp
    added = []
    for s in tk["special_tokens"][:nsp]:
        added.append({"id": s["rank"], "content": s["token_str"], "special": True, "normalized": False,
                      "single_word": False, "lstrip": False, "rstrip": False})
    j = {"version": "1.0", "added_tokens": added, "normalizer": None,
         "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "Split", "pattern": {"Regex": cfg["pattern"]}, "behavior": "Isolated", "invert": False},
             {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
         "decoder": {"type": "ByteLevel"},
         "model": {"type": "BPE", "vocab": vocab, "merges": [], "ignore_merges": True, "byte_fallback": False}}
    json.dump(j, open(dst, "w", encoding="utf-8"), ensure_ascii=False)


def selftest():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((8, 128)).astype(np.float32)
    q, s = quant_int4_grouped(w)
    err = np.abs(dequant_int4_grouped(q, s) - w).max() / np.abs(w).max()
    assert err < 0.08, err
    # e4m3: exact on representable values, saturating, round to nearest
    vals = np.array([0, 1, 1.125, 1.0625, 448, 500, -3.75, 2 ** -9, 0.0137], np.float32)
    got = e4m3_round(vals)
    exp = np.array([0, 1, 1.125, 1.0, 448, 448, -3.75, 2 ** -9, 0.013671875], np.float32)
    assert np.array_equal(got, exp), got
    q8, s8 = quant_int8_rows(w)
    assert np.abs(q8 * s8 - w).max() / np.abs(w).max() < 0.005
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir")
    ap.add_argument("--outdir")
    ap.add_argument("--shard-gb", type=float, default=5.0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--config-only", metavar="DIR", help="write config.json into a container converted before it had one")
    ap.add_argument("--vision-only", action="store_true", help="write only mmproj.gguf, the vision tower, into --outdir")
    a = ap.parse_args()
    if a.config_only:
        print(json.dumps(write_config(a.config_only)))
        return 0
    if np is None:
        sys.exit("convert_nemochonk_int4: numpy is needed to convert (pip install numpy)")
    if a.selftest:
        return selftest()
    if not a.indir or not a.outdir:
        ap.error("--indir and --outdir")
    if a.vision_only:
        return 0 if write_vision(a.indir, a.outdir) else 1
    convert(a.indir, a.outdir, a.shard_gb)


if __name__ == "__main__":
    sys.exit(main())
