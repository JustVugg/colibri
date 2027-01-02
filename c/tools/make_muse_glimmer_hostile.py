#!/usr/bin/env python3
"""Corrupted / hostile tiny Muse Glimmer GGUF fixtures for the muse_glimmer engine tests.

Each variant is a self-contained fixture directory holding a model.gguf that the engine
MUST reject cleanly: a non-zero exit with an error message on stderr — never a crash,
SIGILL, ASAN report, or hang. The attack shapes follow the GGUF vulnerability classes
studied for the D3 slice (KV-count / tensor-count overflow, malformed headers,
truncated data, wrong shapes, non-finite weights).

The base file is the same tiny muse-glimmer.* GGUF that make_muse_glimmer_tiny.py
writes (main-model namespace, never the dflash.* drafter namespace), built with the
same deterministic seed so a hostile fixture differs from the good one ONLY in the
injected corruption.

    python3 tools/make_muse_glimmer_hostile.py --list
    python3 tools/make_muse_glimmer_hostile.py --out /tmp/hostile --variant truncated_gguf
"""
import argparse
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import make_muse_glimmer_tiny as tiny
except ImportError as exc:   # pragma: no cover
    sys.exit(f"Missing deps: {exc}. Run: pip install numpy")

# The GGUF v3 header the tiny writer emits: "GGUF" magic, u32 version, u64 tensor_count,
# u64 kv_count. Offsets below are into the finished file.
_MAGIC_OFF = 0
_TENSOR_COUNT_OFF = 8
_KV_COUNT_OFF = 16


def _base(layers, seed):
    cfg = tiny.tiny_config(layers=layers)
    w = tiny.random_weights(cfg, seed)
    return cfg, w


def _bytes(cfg, w):
    """The full, valid tiny GGUF as bytes (same writer the tiny generator uses)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        tiny.write_gguf(tmp, cfg, w)
        return tmp.read_bytes()
    finally:
        tmp.unlink(missing_ok=True)


def _count_tensors(data):
    return struct.unpack_from("<Q", data, _TENSOR_COUNT_OFF)[0]


VARIANTS = {}


def variant(name):
    def deco(fn):
        VARIANTS[name] = fn
        return fn
    return deco


@variant("nan_weights")
def v_nan_weights(layers, seed):
    """Inject NaN and +Inf into blk.0.attn_q.weight and blk.0.ffn_gate.weight.
    EXPECTED: the engine refuses or produces non-finite logits it rejects — it must
    NOT SIGILL/ASAN/hang; a clean non-zero exit with an error on stderr passes."""
    cfg, w = _base(layers, seed)
    w["blk.0.attn_q.weight"][0, 0] = float("nan")
    w["blk.0.attn_q.weight"][1, 0] = float("inf")
    w["blk.0.ffn_gate.weight"][-1, -1] = float("-inf")
    return _bytes(cfg, w), (
        "nan_weights: NaN/+Inf/-Inf injected into blk.0.attn_q.weight and "
        "blk.0.ffn_gate.weight. Engine must exit non-zero with an error (or refuse "
        "non-finite logits); no crash, no SIGILL, no ASAN report, no hang.")


@variant("truncated_gguf")
def v_truncated(layers, seed):
    """Cut the file mid tensor-data (at 60% of its length).
    EXPECTED: the engine detects the short read at load and exits non-zero with an
    error; it must not read past the end (no ASAN heap-buffer-overflow) or hang."""
    cfg, w = _base(layers, seed)
    data = _bytes(cfg, w)
    cut = len(data) * 6 // 10
    return data[:cut], (
        f"truncated_gguf: file cut at byte {cut} of {len(data)} (mid tensor-data). "
        "Engine must exit non-zero with an error at load; no out-of-bounds read, "
        "no hang.")


@variant("wrong_shape")
def v_wrong_shape(layers, seed):
    """blk.0.attn_q.weight gets 3 extra rows vs the KV-declared geometry
    (rows != num_attention_heads * head_dim over hidden_size).
    EXPECTED: the engine's shape check (mg_need2 / geometry bounds) refuses at load
    with a non-zero exit; no OOB read during inference."""
    cfg, w = _base(layers, seed)
    q = w["blk.0.attn_q.weight"]
    w["blk.0.attn_q.weight"] = __import__("numpy").concatenate(
        [q, q[:3]], axis=0)   # (H*hd + 3, D): rows no longer match the KV geometry
    return _bytes(cfg, w), (
        "wrong_shape: blk.0.attn_q.weight has 3 extra rows vs the KV-declared "
        "geometry. Engine must refuse at load (non-zero exit, shape error on "
        "stderr); no OOB read.")


@variant("kv_overflow")
def v_kv_overflow(layers, seed):
    """GGUF.tensor_count header field inflated by 7 vs the actual tensor count
    (attack-shape per the gguf-radar vuln classes: count-field inconsistency).
    EXPECTED: the engine notices the header lies (missing tensors / short read) and
    exits non-zero with an error; no crash while 'finding' the phantom tensors."""
    cfg, w = _base(layers, seed)
    data = bytearray(_bytes(cfg, w))
    n = struct.unpack_from("<Q", data, _TENSOR_COUNT_OFF)[0]
    struct.pack_into("<Q", data, _TENSOR_COUNT_OFF, n + 7)
    return bytes(data), (
        f"kv_overflow: GGUF.tensor_count patched from {n} to {n + 7} (7 phantom "
        "tensors). Engine must exit non-zero with an error at load; no crash.")


@variant("bad_magic")
def v_bad_magic(layers, seed):
    """Corrupt the GGUF magic header ('GGUF' -> 'GGuX').
    EXPECTED: the engine rejects the file as not-a-GGUF immediately, non-zero exit,
    one clear error line; no hang, no crash."""
    cfg, w = _base(layers, seed)
    data = bytearray(_bytes(cfg, w))
    data[_MAGIC_OFF:_MAGIC_OFF + 4] = b"GGuX"
    return bytes(data), (
        "bad_magic: magic header corrupted to 'GGuX'. Engine must reject it as "
        "not-a-GGUF with a non-zero exit and a clear error.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", help="fixture directory: <out>/<variant>/model.gguf goes here")
    ap.add_argument("--variant", help="variant name (see --list), or 'all'")
    ap.add_argument("--list", action="store_true", help="print available variants and exit")
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--layers", type=int, default=2)
    args = ap.parse_args()

    if args.list:
        for name, fn in VARIANTS.items():
            print(f"{name:16s} {fn.__doc__.strip().splitlines()[0]}")
        return
    if not args.out or not args.variant:
        sys.exit("need --out and --variant (or --list)")

    names = list(VARIANTS) if args.variant == "all" else [args.variant]
    for name in names:
        if name not in VARIANTS:
            sys.exit(f"unknown variant {name!r}; available: {', '.join(VARIANTS)}")
        data, expected = VARIANTS[name](args.layers, args.seed)
        d = Path(args.out) / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.gguf").write_bytes(data)
        (d / "EXPECTED.txt").write_text(expected + "\n")
        print(f"{name} -> {d / 'model.gguf'} ({len(data)} bytes)")
        print(f"  {expected}")


if __name__ == "__main__":
    main()