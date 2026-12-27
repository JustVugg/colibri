"""
GLM-5.4 (zai-org/GLM-5.4, model_type glm_loop) -> colibri container.

GLM-5.4 is Z.ai's first Loop Transformer: the decoder stores 78 layers, but
layers 26..53 run twice per forward pass (26 prelude + 2 x 28 loop + 24 coda =
106 executed slots).  The GLM engine (colibri.c) runs this loop on the CPU; this
converter turns the released checkpoint into the flat layout colibri.c reads:

  - `model.language_model.layers.N.*`  -> `model.layers.N.*`
  - `model.language_model.embed_tokens.weight` -> `model.embed_tokens.weight`
  - `model.language_model.norm.weight` -> `model.norm.weight`
  - `lm_head.weight`, `loop_region_gate_1_{0,1}.{weight,bias}` stay as they are
  - the vision tower (`model.visual.*`) and the MTP layer (layer 78) are not
    emitted yet: text-only inference, no speculative decoding
  - routed experts (`mlp.experts.*.weight`) become int4 group-scaled at 64
    (`name` U8 nibbles + `name.qs` F32 scales, the GLM-5.2 container format)
  - every other weight stays BF16 (F32 for norms/bias/router), and the engine
    picks their load-time precision as it does for GLM-5.3-Flash
  - the released weights are MXFP8 e4m3 with 1x32 UE8M0 block scales
    (`quantization_config`: mxfp8, weight_block_size [1, 32], scale_fmt ue8m0):
    W = e4m3 * 2^(scale_uint8 - 127), one scale per 32 input columns

The output `config.json` is the flat text config the engine reads; the HF
original is kept beside it as `config.hf.json`.

Disk-safe: one source shard is present at a time; the output grows as each
shard is converted.  Resume is tracked in `.glm54-progress.json`.

Usage:
  python3 tools/convert_glm54.py --outdir /path/glm54_i4 --min-free-gb 30
  python3 tools/convert_glm54.py --indir /path/GLM-5.4 --outdir /path/glm54_i4
  python3 tools/convert_glm54.py --outdir /path/glm54_i4 --limit-shards 1
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

REPO = "zai-org/GLM-5.4"
META_FILES = ("config.json", "generation_config.json", "tokenizer.json",
              "tokenizer_config.json", "processor_config.json", "chat_template.jinja")
BLOCK = 32                      # MXFP8 block size along the input dimension


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def guard_space(outdir, min_free_gb):
    have = free_gb(outdir)
    if have < min_free_gb:
        raise SystemExit(f"ERROR: {outdir}: {have:.1f} GB free, need at least {min_free_gb} GB. "
                         f"Free space or lower --min-free-gb.")


def quant_int4_grouped(w, gs=64):
    """int4 group-scaled: one scale every `gs` elements along the input axis.
    Same math and nibble packing as convert_fp8_to_int4.py / quant.h."""
    O, I = w.shape
    qmax = 7
    ngroups = (I + gs - 1) // gs
    Ipad = ngroups * gs
    wpad = np.zeros((O, Ipad), np.float32)
    wpad[:, :I] = w
    wr = wpad.reshape(O, ngroups, gs)
    amax = np.abs(wr).max(axis=2, keepdims=True)
    s = np.maximum(amax / qmax, 1e-8)
    q = np.clip(np.rint(wr / s), -8, qmax).astype(np.int32)
    q = q.reshape(O, Ipad)[:, :I]
    rb = (I + 1) // 2
    out = np.zeros((O, rb), np.uint8)
    v0 = (q[:, 0::2] + 8).astype(np.uint8)
    out[:, :v0.shape[1]] = v0
    if I > 1:
        v1 = (q[:, 1::2] + 8).astype(np.uint8)
        out[:, :v1.shape[1]] |= (v1 << 4)
    return out.reshape(-1), s[:, :, 0].astype(np.float32).reshape(-1)


def tensor_name(src, n_layers):
    """HF name -> the name colibri.c reads, or None for tensors not converted."""
    if src.endswith("_scale_inv") or src.endswith("_scale") or src.endswith("qscale_weight"):
        return None
    if src.startswith("model.visual.") or src.startswith("visual."):
        return None                                  # vision tower (not yet emitted)
    if src in ("lm_head.weight", "loop_region_gate_1_0.weight", "loop_region_gate_1_0.bias",
               "loop_region_gate_1_1.weight", "loop_region_gate_1_1.bias"):
        return src
    if src == "model.language_model.embed_tokens.weight":
        return "model.embed_tokens.weight"
    if src == "model.language_model.norm.weight":
        return "model.norm.weight"
    prefix = "model.language_model.layers."
    if src.startswith(prefix):
        rest = src[len(prefix):]
        idx, _, tail = rest.partition(".")
        if not idx.isdigit() or not tail:
            raise KeyError(src)
        layer = int(idx)
        if layer >= n_layers:
            return None                              # MTP layer: not emitted yet
        return f"model.layers.{layer}.{tail}"
    raise KeyError(src)


def classify(name):
    """expert | f32 | bf16"""
    if ".mlp.experts." in name and name.endswith(".weight"):
        return "expert"
    if name.endswith((".bias", "norm.weight", "layernorm.weight", "e_score_correction_bias")):
        return "f32"
    if name == "mlp.gate.weight" or name.endswith(".mlp.gate.weight"):
        return "f32"                                  # router: small and sensitive
    return "bf16"


def dequant(f, name, keys):
    """F8_E4M3 + MXFP8 1x32 UE8M0 block scales -> f32; BF16/F16/F32 -> f32."""
    import torch
    sl = f.get_slice(name)
    dt = sl.get_dtype()
    if dt in ("F8_E4M3", "float8_e4m3fn"):
        w = f.get_tensor(name).to(torch.float32).numpy()
        scale_name = name + "_scale_inv"
        if scale_name not in keys:
            raise KeyError(f"{name}: F8_E4M3 weight without {scale_name}")
        sc = f.get_tensor(scale_name)
        if hasattr(torch, "float8_e8m0fnu") and sc.dtype == torch.float8_e8m0fnu:
            sc = sc.to(torch.float32).numpy()
        else:
            sc = sc.to(torch.uint8).numpy()
            sc = np.ldexp(np.ones(sc.shape, np.float32), sc.astype(np.int16) - 127)
        O, I = w.shape
        nb = (I + BLOCK - 1) // BLOCK
        if sc.shape != (O, nb):
            raise ValueError(f"{name}: scale shape {sc.shape}, expected {(O, nb)} for MXFP8 1x{BLOCK}")
        rep = np.repeat(sc.astype(np.float32), BLOCK, axis=1)[:, :I]
        return w * rep
    return f.get_tensor(name).to(torch.float32).numpy()


def convert_shard(path, group_size=64):
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch
    # Layer count from the source config; the MTP head (layer 78) is skipped by
    # tensor_name using it.
    n_layers = convert_shard.n_layers
    out = {}
    with safe_open(path, framework="pt") as f:
        keys = set(f.keys())
        for src in f.keys():
            name = tensor_name(src, n_layers)
            if name is None:
                continue
            kind = classify(name)
            w = dequant(f, src, keys)
            if kind == "expert":
                if w.ndim != 2:
                    raise ValueError(f"{name}: expert weight is not a matrix")
                q, s = quant_int4_grouped(w, group_size)
                out[name] = torch.from_numpy(q)
                out[name + ".qs"] = torch.from_numpy(s)
            elif kind == "f32":
                out[name] = torch.from_numpy(np.ascontiguousarray(w.astype(np.float32)))
            else:
                if w.ndim == 2:
                    t = torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)
                else:
                    t = torch.from_numpy(np.ascontiguousarray(w.astype(np.float32)))
                out[name] = t
    return out, save_file


convert_shard.n_layers = 78


def engine_config(cfg):
    """The HF config (text_config inside a multimodal wrapper) as the flat one
    colibri.c's load_cfg reads."""
    if "text_config" not in cfg:
        flat = dict(cfg)
        flat["model_type"] = "glm_loop"
        return flat
    t = cfg["text_config"]
    flat = dict(t)
    flat["model_type"] = "glm_loop"
    flat.pop("dtype", None)
    eos = cfg.get("eos_token_id", t.get("eos_token_id"))
    if eos is not None:
        flat["eos_token_id"] = eos
    # the engine's loader reads the model_type at the top level; the loop keys,
    # indexer_types and rope_parameters are already flat inside text_config
    return flat


def write_config(outdir):
    path = os.path.join(outdir, "config.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    if cfg.get("model_type") in ("glm_loop", "glm_loop_text") and "text_config" in cfg:
        shutil.copy(path, os.path.join(outdir, "config.hf.json"))
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(engine_config(cfg), fh, indent=1)
            fh.write("\n")
        print("[GLM54] config.json: the engine's flat text config; HF original kept as "
              "config.hf.json", flush=True)
    elif cfg.get("model_type") == "glm_loop_text":
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(engine_config(cfg), fh, indent=1)
            fh.write("\n")
    gen = os.path.join(outdir, "generation_config.json")
    if not os.path.exists(gen):
        try:
            with open(path, encoding="utf-8") as fh:
                cur = json.load(fh)
        except (OSError, ValueError):
            cur = {}
        ids = cur.get("eos_token_id")
        hf = os.path.join(outdir, "config.hf.json")
        if os.path.exists(hf):
            try:
                with open(hf, encoding="utf-8") as fh:
                    ids = json.load(fh).get("eos_token_id", ids)
            except (OSError, ValueError):
                pass
        if ids is not None:
            with open(gen, "w", encoding="utf-8") as fh:
                json.dump({"eos_token_id": ids}, fh, indent=2)
                fh.write("\n")


def copy_meta(src_dir, outdir):
    for name in META_FILES:
        src = os.path.join(src_dir, name)
        if os.path.isfile(src) and not os.path.exists(os.path.join(outdir, name)):
            shutil.copy(src, os.path.join(outdir, name))


def convert_local_shards(shards, outdir, meta_dir, group_size, resume_path):
    params = {"group_size": group_size}
    prog = {}
    if os.path.exists(resume_path):
        try:
            prog = json.load(open(resume_path, encoding="utf-8"))
        except (OSError, ValueError):
            prog = {}
        if prog and prog.get("params") not in (None, params):
            raise SystemExit(f"ERROR: {resume_path} records {prog.get('params')}; this run uses "
                             f"{params}. Use a fresh --outdir.")
    done = prog.setdefault("shards", {})
    prog["params"] = params
    copy_meta(meta_dir, outdir)
    write_config(outdir)
    emitted = sum(1 for v in done.values() if v)
    for index, shard in enumerate(shards):
        key = os.path.basename(shard)
        prev = done.get(key)
        if prev is not None and (prev == "" or os.path.exists(os.path.join(outdir, prev))):
            continue
        t0 = time.time()
        tensors, save_file = convert_shard(shard, group_size)
        name = ""
        if tensors:
            name = f"out-{emitted:05d}.safetensors"
            tmp = os.path.join(outdir, name + ".tmp")
            save_file(tensors, tmp, metadata={"format": "pt"})
            os.replace(tmp, os.path.join(outdir, name))
            emitted += 1
        done[key] = name
        json.dump(prog, open(resume_path, "w", encoding="utf-8"))
        print(f"[{index + 1}/{len(shards)}] {key}: {len(tensors)} tensors, "
              f"{os.path.getsize(shard) / 1e9:.2f} GB source, {time.time() - t0:.0f}s",
              flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert GLM-5.4 (glm_loop) to the colibri container")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--indir", default=None, help="directory with already-downloaded shards")
    ap.add_argument("--group-size", type=int, default=64, help="int4 group size for routed experts")
    ap.add_argument("--min-free-gb", type=float, default=30.0)
    ap.add_argument("--limit-shards", type=int, default=0)
    ap.add_argument("--keep-source", action="store_true", help="keep downloaded source shards")
    ap.add_argument("--jobs", type=int, default=1, help="accepted for CLI compatibility; shards are converted serially")
    ap.add_argument("--ebits", type=int, default=None, help="accepted for CLI compatibility; experts are int4-g64")
    ap.add_argument("--io-bits", type=int, default=None, help="accepted for CLI compatibility")
    ap.add_argument("--xbits", type=int, default=None, help="accepted for CLI compatibility")
    ap.add_argument("--mtp", action="store_true", help="not supported yet for GLM-5.4")
    args, _unknown = ap.parse_known_args(argv)
    if args.mtp:
        print("[GLM54] the MTP head (layer 78) is not emitted yet: nothing to do for --mtp; "
              "run without --mtp for the text checkpoint", flush=True)
        return 0
    if args.group_size <= 0:
        raise SystemExit("ERROR: --group-size must be positive")
    os.makedirs(args.outdir, exist_ok=True)
    resume_path = os.path.join(args.outdir, ".glm54-progress.json")

    if args.indir:
        src_dir = args.indir
        shards = sorted(p for p in
                        (os.path.join(src_dir, f) for f in os.listdir(src_dir))
                        if p.endswith(".safetensors"))
        if not shards:
            raise SystemExit(f"ERROR: no .safetensors shards in {src_dir}")
        # layer count from the source config (78 for GLM-5.4)
        try:
            with open(os.path.join(src_dir, "config.json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
            convert_shard.n_layers = int(cfg.get("text_config", cfg)["num_hidden_layers"])
        except (OSError, ValueError, KeyError) as exc:
            raise SystemExit(f"ERROR: cannot read {src_dir}/config.json: {exc}")
        if args.limit_shards:
            shards = shards[:args.limit_shards]
        convert_local_shards(shards, args.outdir, src_dir, args.group_size, resume_path)
        return 0

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise SystemExit("ERROR: --repo needs huggingface_hub (pip install huggingface_hub); "
                         "or pass --indir with local shards") from exc
    api = HfApi()
    info = api.model_info(args.repo, files_metadata=True)
    sizes = {s.rfilename: (s.size or 0) for s in info.siblings}
    shards = sorted(f for f in sizes if f.endswith(".safetensors"))
    if not shards:
        raise SystemExit(f"ERROR: no .safetensors shards in {args.repo}")
    if args.limit_shards:
        shards = shards[:args.limit_shards]
    cache = os.path.join(args.outdir, "_src")
    os.makedirs(cache, exist_ok=True)
    meta_dir = os.path.join(args.outdir, "_meta")
    os.makedirs(meta_dir, exist_ok=True)
    for meta in META_FILES:
        if meta in sizes:
            try:
                shutil.copy(hf_hub_download(args.repo, meta, local_dir=meta_dir),
                            os.path.join(args.outdir, meta))
            except Exception as exc:   # noqa: BLE001
                print(f"[meta] {meta}: {exc}", flush=True)
    cfg_path = os.path.join(args.outdir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        convert_shard.n_layers = int(cfg.get("text_config", cfg)["num_hidden_layers"])
    write_config(args.outdir)
    params = {"group_size": args.group_size}
    prog = {}
    if os.path.exists(resume_path):
        try:
            prog = json.load(open(resume_path, encoding="utf-8"))
        except (OSError, ValueError):
            prog = {}
        if prog and prog.get("params") not in (None, params):
            raise SystemExit(f"ERROR: {resume_path} records {prog.get('params')}; this run uses "
                             f"{params}. Use a fresh --outdir.")
    done = prog.setdefault("shards", {})
    prog["params"] = params
    emitted = sum(1 for v in done.values() if v)
    for index, shard in enumerate(shards):
        prev = done.get(shard)
        if prev is not None and (prev == "" or os.path.exists(os.path.join(args.outdir, prev))):
            continue
        guard_space(args.outdir, args.min_free_gb)
        local = os.path.join(cache, os.path.basename(shard))
        already = os.path.exists(local)
        if not already:
            local = hf_hub_download(args.repo, shard, local_dir=cache)
        t0 = time.time()
        tensors, save_file = convert_shard(local, args.group_size)
        name = ""
        if tensors:
            name = f"out-{emitted:05d}.safetensors"
            tmp = os.path.join(args.outdir, name + ".tmp")
            save_file(tensors, tmp, metadata={"format": "pt"})
            os.replace(tmp, os.path.join(args.outdir, name))
            emitted += 1
        if not already and not args.keep_source:
            try:
                os.remove(local)
            except OSError:
                pass
        done[shard] = name
        json.dump(prog, open(resume_path, "w", encoding="utf-8"))
        print(f"[{index + 1}/{len(shards)}] {shard}: {len(tensors)} tensors, {time.time() - t0:.0f}s",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
