#!/usr/bin/env python3
"""C30e E1 reproducible layer-0 gate/up dump comparison and independent oracle.

Read-only research instrument. It never loads a model, runs inference, or
touches a service. It consumes two preserved C30E_FIRST_DIVERGENCE operation
dumps (from an isolated diagnostic build, one CPU arm and one Metal arm) and
optionally a target GGUF file, then:

  1. Verifies the dumps carry identical expert IDs, input row, activation codes
     and scales, and reports the first/maximum gate/up, activation and down
     output differences.
  2. With --gguf, parses only the GGUF header, preads one expert's gate matrix
     by byte offset, and recomputes each IQ2_XXS dot independently in double
     precision from the canonical grid/sign tables, signed int8 activation
     codes, reconstructed sub-block scales and exact activation scales. It then
     compares the recorded CPU and Metal outputs to that oracle.

The oracle shares the repository's canonical grid/sign tables, so it tests
field layout, scale reconstruction, activation identity and reduction, not
table provenance. It introduces no acceptance tolerance and does not replace
gq_matmul's established CPU reference. Raw dumps contain model intermediates
and must stay outside version control; pass them on the command line.

Usage (no model load; the GGUF is only read for one tensor's bytes):
  python3 c/tools/c30e_e1_dump_oracle.py \
      --cpu DUMP_CPU --metal DUMP_METAL \
      --gguf MODEL.gguf --grids c/ggml_grids.h \
      --tensor blk.0.ffn_gate_exps.weight --hidden 2048 --inter 512

Omit --gguf to run only the dump-vs-dump comparison.
"""
import argparse
import math
import re
import struct
import sys
from pathlib import Path

REPO_C = Path(__file__).resolve().parents[1]  # .../c


def load_tables(grids_path):
    """Read the canonical IQ2_XXS grid and sign-selector tables from ggml_grids.h."""
    text = Path(grids_path).read_text(encoding="utf-8")

    def extract(name):
        m = re.search(r"GGML_%s\[(\d+)\]\s*=\s*\{(.*?)\};" % name, text, re.S)
        if not m:
            raise SystemExit("table GGML_%s not found in %s" % (name, grids_path))
        vals = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(2))]
        if len(vals) != int(m.group(1)):
            raise SystemExit("GGML_%s length %d != %s" % (name, len(vals), m.group(1)))
        return vals

    grid = extract("IQ2XXS_GRID")
    signs = extract("KSIGNS_IQ2XS")
    if len(grid) != 2048 or len(signs) != 128:
        raise SystemExit("unexpected canonical table sizes")
    return grid, signs


class GGUFHeader:
    """Minimal read-only GGUF header parser: metadata and tensor table only."""

    WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    PACK = {1: "B", 2: "H", 4: "I", 8: "Q"}

    def __init__(self, path):
        self.f = open(path, "rb")
        head = self.f.read(32 << 20)  # header only; a quantized model's header is a few MB
        if head[:4] != b"GGUF":
            raise SystemExit("%s is not a GGUF file" % path)
        o = 8
        nt = struct.unpack_from("<Q", head, o)[0]; o += 8
        nk = struct.unpack_from("<Q", head, o)[0]; o += 8

        def cstr(b, p):
            n = struct.unpack_from("<Q", b, p)[0]; p += 8
            return b[p:p + n].decode("utf-8", "replace"), p + n

        def skip(b, p, t):
            if t in self.WIDTH:
                return p + self.WIDTH[t]
            if t == 8:
                return p + 8 + struct.unpack_from("<Q", b, p)[0]
            if t == 9:
                et = struct.unpack_from("<I", b, p)[0]; p += 4
                n = struct.unpack_from("<Q", b, p)[0]; p += 8
                if et in self.WIDTH:
                    return p + self.WIDTH[et] * n
                for _ in range(n):
                    p = skip(b, p, et)
                return p
            raise SystemExit("unknown GGUF value type %d" % t)

        def value(b, p, t):
            if t in (4, 10):
                fmt = "<I" if t == 4 else "<Q"
                return struct.unpack_from(fmt, b, p)[0], p + self.WIDTH[t]
            if t == 9:
                et = struct.unpack_from("<I", b, p)[0]; p += 4
                n = struct.unpack_from("<Q", b, p)[0]; p += 8
                if et == 8:  # string arrays: skip, do not materialize
                    for _ in range(n):
                        _, p = cstr(b, p)
                    return None, p
                es = self.WIDTH.get(et)
                if es is None:
                    raise SystemExit("unsupported GGUF array element type %d" % et)
                return list(struct.unpack_from("<%d%s" % (n, self.PACK[es]), b, p)), p + es * n
            return None, skip(b, p, t)

        self.meta = {}
        for _ in range(nk):
            key, o = cstr(head, o)
            t = struct.unpack_from("<I", head, o)[0]; o += 4
            val, o = value(head, o, t)
            self.meta[key] = val
        self.tensors = {}
        for _ in range(nt):
            name, o = cstr(head, o)
            nd = struct.unpack_from("<I", head, o)[0]; o += 4
            dims = list(struct.unpack_from("<%dQ" % nd, head, o)); o += 8 * nd
            ty = struct.unpack_from("<I", head, o)[0]; o += 4
            rel = struct.unpack_from("<Q", head, o)[0]; o += 8
            self.tensors[name] = (dims, ty, rel)
        self.header_end = o
        align = self.meta.get("general.alignment", 32)
        self.data_start = (o + align - 1) // align * align

    def absolute_offset(self, name):
        dims, ty, rel = self.tensors[name]
        return self.data_start + rel, dims, ty

    def read(self, abs_off, nbytes):
        self.f.seek(abs_off)
        b = self.f.read(nbytes)
        if len(b) != nbytes:
            raise SystemExit("short read at %d: got %d of %d bytes" % (abs_off, len(b), nbytes))
        return b

    def close(self):
        self.f.close()


def parse_dump(path, hidden, inter):
    """Parse a C30E_FIRST_DIVERGENCE op dump. Activation codes are SIGNED int8."""
    b = Path(path).read_bytes()
    off = 0
    n = struct.unpack_from("<i", b, off)[0]; off += 4
    ids = list(struct.unpack_from("<%di" % n, b, off)); off += 4 * n
    x = list(struct.unpack_from("<%df" % hidden, b, off)); off += 4 * hidden
    raw_q = b[off:off + hidden]; off += hidden
    q = [c - 256 if c > 127 else c for c in raw_q]  # int8, NOT unsigned bytes
    d = list(struct.unpack_from("<%df" % (hidden // 32), b, off)); off += 4 * (hidden // 32)
    gu = list(struct.unpack_from("<%df" % (n * 2 * inter), b, off)); off += 4 * n * 2 * inter
    h = list(struct.unpack_from("<%df" % (n * inter), b, off)); off += 4 * n * inter
    y = list(struct.unpack_from("<%df" % (n * hidden), b, off)); off += 4 * n * hidden
    if off != len(b):
        raise SystemExit("%s: parsed %d of %d bytes (hidden=%d inter=%d)"
                         % (path, off, len(b), hidden, inter))
    if n <= 0 or any(eid < 0 for eid in ids):
        raise SystemExit("%s: invalid expert count or negative expert id" % path)
    for name, values in (("x", x), ("d", d), ("gate/up", gu), ("activation", h), ("down", y)):
        if not all(math.isfinite(v) for v in values):
            raise SystemExit("%s: non-finite %s value" % (path, name))
    return dict(n=n, ids=ids, x=x, q=q, d=d, gu=gu, h=h, y=y)


def parse_prefill(path):
    """Read the exclusive C30EPF01 capture; reject truncation or ambiguous rows."""
    with Path(path).open("rb") as f:
        def take(code, n):
            fmt = f"<{n}{code}"
            data = f.read(struct.calcsize(fmt))
            if len(data) != struct.calcsize(fmt):
                raise ValueError(f"{path}: truncated capture")
            values = struct.unpack(fmt, data)
            if code == "f" and not all(math.isfinite(v) for v in values):
                raise ValueError(f"{path}: non-finite capture")
            return values

        if f.read(8) != b"C30EPF01":
            raise ValueError(f"{path}: invalid prefill capture magic")
        pos, layer, row, rows, d, i, e, k = take("i", 8)
        if (pos < 0 or layer < 0 or rows != 8 or not 0 <= row < rows or
                not 0 < d <= 4096 or d % 256 or not 0 < i <= 2048 or
                not 0 < e <= 1024 or not 0 < k <= min(e, 16)):
            raise ValueError(f"{path}: invalid prefill coordinates/dimensions")
        before, router_x, logits, probs = (take("f", n) for n in (d, d, e, e))
        ids, weights = take("i", k), take("f", k)
        if len(set(ids)) != k or any(not 0 <= expert < e for expert in ids):
            raise ValueError(f"{path}: invalid routed expert IDs")
        selected = dict(zip(ids, weights))
        batches = {}
        for expected_id in sorted(ids):
            expert, n, local, metal = take("i", 4)
            if expert != expected_id or not 0 < n <= rows or not 0 <= local < n or metal not in (0, 1):
                raise ValueError(f"{path}: invalid expert batch header")
            token_rows, batch_weights = take("i", n), take("f", n)
            if (tuple(sorted(set(token_rows))) != token_rows or
                    not all(0 <= t < rows for t in token_rows) or token_rows[local] != row or
                    batch_weights[local] != selected[expert]):
                raise ValueError(f"{path}: invalid expert row mapping")
            batch = {"rows": token_rows, "local_row": local, "metal": bool(metal),
                     "weights": batch_weights}
            for name, code, width in (("x", "f", d), ("q", "b", d), ("d", "f", d // 32),
                                       ("gate", "f", i), ("up", "f", i),
                                       ("activation", "f", i), ("down", "f", d)):
                batch[name] = tuple(take(code, width) for _ in range(n))
            if batch["x"][local] != router_x:
                raise ValueError(f"{path}: gate/up input does not match router input row")
            batches[expert] = batch
        routed, moe, final = (take("f", d) for _ in range(3))
        if f.read(8) != b"COMPLETE" or f.read(1):
            raise ValueError(f"{path}: missing completion footer or trailing bytes")
    return dict(selection=(pos, layer, row, rows), dimensions=(d, i, e, k),
                before=before, router_x=router_x, logits=logits, probs=probs,
                ids=ids, weights=weights, batches=batches, routed=routed, moe=moe, final=final)


def compare_prefill(cpu, metal, gguf, grids):
    if any(cpu[k] != metal[k] for k in ("selection", "dimensions")):
        raise ValueError("CPU/Metal selection or dimensions differ")
    pos, layer, row, rows = cpu["selection"]
    d, i, e, _ = cpu["dimensions"]
    print(f"prefill position={pos} layer={layer} row={row} S={rows}")
    for name in ("before", "router_x", "logits", "probs", "weights", "routed", "moe", "final"):
        diff_report(name, cpu[name], metal[name], len(cpu[name]))
    print(f"ordered experts: CPU={cpu['ids']} Metal={metal['ids']}")
    for expert in sorted(cpu["batches"].keys() & metal["batches"].keys()):
        a, b = cpu["batches"][expert], metal["batches"][expert]
        print(f"expert {expert}: gathered rows CPU={a['rows']} Metal={b['rows']}; "
              f"GPU consumed CPU={a['metal']} Metal={b['metal']}")
        for name in ("x", "q", "d", "gate", "up", "activation", "down"):
            av, bv = a[name][a["local_row"]], b[name][b["local_row"]]
            diff_report(name, av, bv, len(av))
        if any(a[key] != b[key] for key in ("rows", "x", "q", "d")):
            print("  Different gathered shape or inputs; this is not a backend-only comparison.")
    for label, capture in (("CPU", cpu), ("Metal", metal)):
        batches = capture["batches"]
        routed_ref = [math.fsum(b["weights"][b["local_row"]] * b["down"][b["local_row"]][j]
                                for b in batches.values()) for j in range(d)]
        residual_ref = [struct.unpack("<f", struct.pack("<f", a + b))[0]
                        for a, b in zip(capture["before"], capture["moe"])]
        diff_report(label + " routed vs double reference", routed_ref, capture["routed"], d)
        diff_report(label + " final residual vs rounded add", residual_ref, capture["final"], d)
    if not gguf:
        return
    grid, signs = load_tables(grids)
    gh = GGUFHeader(gguf)
    # Diagnostic scale for ordinary binary32 rounding: conservatively allow
    # one accumulation per 8-code group, plus four scale/product roundings.
    # This assumes finite normal intermediates and does not model FTZ.
    nu = (d // 8 + 4) * 2.0 ** -24
    gamma = nu / (1 - nu)
    try:
        for matrix in ("gate", "up"):
            name = f"blk.{layer}.ffn_{matrix}_exps.weight"
            offset, dims, ty = gh.absolute_offset(name)
            if tuple(dims) != (d, i, e) or ty != 16:
                raise ValueError(f"{name}: capture/weight dimensions or IQ2_XXS type mismatch")
            size = (d // 256) * 66 * i
            for expert in sorted(cpu["batches"].keys() | metal["batches"].keys()):
                weights = gh.read(offset + expert * size, size)
                if len(weights) != size:
                    raise ValueError(f"{name}: short read for expert {expert}")
                for label, capture in (("CPU", cpu), ("Metal", metal)):
                    batch = capture["batches"].get(expert)
                    if batch is None:
                        continue
                    for r, token_row in enumerate(batch["rows"]):
                        magnitude = []
                        ref = oracle_row(weights, batch["q"][r], batch["d"][r],
                                         d, i, grid, signs, magnitude)
                        if not all(math.isfinite(v) for v in ref):
                            raise ValueError(f"{name}: non-finite reference for expert {expert}")
                        observed = batch[matrix][r]
                        diff_report(f"{label} {matrix} expert {expert} token row {token_row} vs oracle",
                                    ref, observed, i)
                        outside = sum(abs(a - b) > gamma * scale
                                      for a, b, scale in zip(observed, ref, magnitude))
                        print(f"  outside indicative FP32 rounding envelope: {outside}/{i}")
    finally:
        gh.close()


def diff_report(name, a, b, nelem):
    pairs = [(abs(a[i] - b[i]), i, a[i], b[i]) for i in range(nelem) if a[i] != b[i]]
    if not pairs:
        print("%s: identical (%d elements)" % (name, nelem))
        return
    worst = max(pairs)
    first = min(pairs, key=lambda t: t[1])
    peak = max(abs(v) for v in a) or 1.0
    print("%s: %d/%d differ; first[%d] cpu=%.9g metal=%.9g; max_abs=%.9g at[%d] "
          "cpu=%.9g metal=%.9g; normalized=%.3g"
          % (name, len(pairs), nelem, first[1], first[2], first[3],
             worst[0], worst[1], worst[2], worst[3], worst[0] / peak))


def half(h):
    """IEEE binary16 decode, matching ggml_quants.h gq_f16 on this host."""
    sign = -1.0 if (h & 0x8000) else 1.0
    exp = (h >> 10) & 0x1f
    frac = h & 0x3ff
    if exp == 0:
        return sign * 2.0 ** -14 * (frac / 1024.0)
    if exp == 31:
        return float("nan") if frac else sign * float("inf")
    return sign * 2.0 ** (exp - 15) * (1.0 + frac / 1024.0)


def oracle_row(w, q, d, hidden, inter, grid, signs, magnitude=None):
    """Independent double-precision dot for one expert matrix.

    w: inter rows of (hidden/256)*66 bytes. Scale reconstruction is
    d_block * (0.5 + nibble) * 0.25 times the activation scale d[..]; each
    signed grid code multiplies a signed int8 activation code; terms are
    accumulated in double.
    """
    rb = (hidden // 256) * 66
    out = []
    for o in range(inter):
        wr = w[o * rb:(o + 1) * rb]
        total = 0.0
        abs_total = 0.0
        for blk in range(hidden // 256):
            b = wr[blk * 66:(blk + 1) * 66]
            dh = half(b[0] | (b[1] << 8))
            for sb in range(8):
                p = 2 + sb * 8
                indices = struct.unpack_from("<I", b, p)[0]
                metadata = struct.unpack_from("<I", b, p + 4)[0]
                nibble = metadata >> 28
                block_scale = dh * (0.5 + nibble) * 0.25
                scale = block_scale * d[blk * 8 + sb]
                dot = 0
                for lane in range(4):
                    idx = (indices >> (8 * lane)) & 0xff
                    sign_mask = signs[(metadata >> (7 * lane)) & 0x7f]
                    base = blk * 256 + sb * 32 + lane * 8
                    dot8 = 0
                    for j in range(8):
                        code = grid[idx * 8 + j]
                        if sign_mask & (1 << j):
                            code = -code
                        dot8 += code * q[base + j]
                    dot += dot8
                    if magnitude is not None:
                        abs_total += abs(dot8 * scale)
                total += dot * scale
        out.append(total)
        if magnitude is not None:
            magnitude.append(abs_total)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", required=True, help="CPU-arm C30E op dump")
    ap.add_argument("--metal", required=True, help="Metal-arm C30E op dump")
    ap.add_argument("--gguf", help="target GGUF (header + one tensor's bytes only)")
    ap.add_argument("--prefill", action="store_true", help="read C30EPF01 instead of legacy decode dumps")
    ap.add_argument("--grids", default=str(REPO_C / "ggml_grids.h"),
                    help="canonical grid/sign header (default: c/ggml_grids.h)")
    ap.add_argument("--tensor", default="blk.0.ffn_gate_exps.weight",
                    help="gate tensor name (default: blk.0.ffn_gate_exps.weight)")
    ap.add_argument("--hidden", type=int, default=2048, help="model hidden size D")
    ap.add_argument("--inter", type=int, default=512, help="expert intermediate size I")
    ap.add_argument("--expert-slot", type=int, default=0,
                    help="dump slot for the detailed lane report")
    args = ap.parse_args(argv)
    if args.prefill:
        try:
            compare_prefill(parse_prefill(args.cpu), parse_prefill(args.metal), args.gguf, args.grids)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc))
        return 0

    hidden, inter = args.hidden, args.inter
    if hidden <= 0 or hidden % 256 or inter <= 0 or args.expert_slot < 0:
        raise SystemExit("hidden/inter/expert-slot arguments are out of range")
    cpu = parse_dump(args.cpu, hidden, inter)
    met = parse_dump(args.metal, hidden, inter)
    n = cpu["n"]
    if n != met["n"]:
        raise SystemExit("dumps have different expert counts")
    if args.expert_slot >= n:
        raise SystemExit("expert slot %d out of range (n=%d)" % (args.expert_slot, n))
    for key in ("ids", "x", "q", "d"):
        if cpu[key] != met[key]:
            raise SystemExit("dumps differ in %s (not a matched-input comparison)" % key)
    print("matched dumps: n=%d ids/x/codes/scales identical; expert ids=%s"
          % (n, cpu["ids"]))
    diff_report("gate/up", cpu["gu"], met["gu"], n * 2 * inter)
    diff_report("activation", cpu["h"], met["h"], n * inter)
    diff_report("down", cpu["y"], met["y"], n * hidden)

    first = next((i for i in range(inter) if
                  cpu["gu"][args.expert_slot * 2 * inter + i] !=
                  met["gu"][args.expert_slot * 2 * inter + i]), None)
    print("first gate/up lane difference in slot %d: %s" % (args.expert_slot, first))
    if not args.gguf:
        print("no --gguf given: skipped independent oracle")
        return 0

    grid, signs = load_tables(args.grids)
    gh = GGUFHeader(args.gguf)
    try:
        abs_off, dims, ty = gh.absolute_offset(args.tensor)
        nexp = dims[2]
        if any(eid >= nexp for eid in cpu["ids"]):
            raise SystemExit("dump contains expert id outside GGUF tensor expert range")
        eb_g_from_header = gh_header_nbytes(gh, args.tensor) // nexp
        eb_g = (hidden // 256) * 66 * inter
        if eb_g_from_header != eb_g:
            raise SystemExit("tensor bytes/expert %d != derived %d"
                             % (eb_g_from_header, eb_g))
        print("GGUF tensor %s: dims=%s type=%d data_start=%d abs_offset=%d "
              "bytes/expert=%d experts=%d"
              % (args.tensor, list(dims), ty, gh.data_start, abs_off, eb_g, nexp))

        max_cpu = max_metal = 0.0
        for k, eid in enumerate(cpu["ids"]):
            w = gh.read(abs_off + eid * eb_g, eb_g)
            oracle = oracle_row(w, cpu["q"], cpu["d"], hidden, inter, grid, signs)
            c = cpu["gu"][k * 2 * inter:k * 2 * inter + inter]
            m = met["gu"][k * 2 * inter:k * 2 * inter + inter]
            if not all(math.isfinite(v) for v in oracle):
                raise SystemExit("non-finite oracle result for expert slot %d" % k)
            peak = max(abs(v) for v in oracle) or 1.0
            mc = max(abs(oracle[i] - c[i]) for i in range(inter))
            mm = max(abs(oracle[i] - m[i]) for i in range(inter))
            max_cpu = max(max_cpu, mc)
            max_metal = max(max_metal, mm)
            if k == args.expert_slot:
                print("slot %d expert %d: peak=%.6g max|cpu-oracle|=%.6g (%.3g rel) "
                      "max|metal-oracle|=%.6g (%.3g rel)"
                      % (k, eid, peak, mc, mc / peak, mm, mm / peak))
                li = first if first is not None else 0
                print("  lane %d: cpu=%.9g metal=%.9g oracle=%.12g "
                      "(cpu-met=%.3g cpu-oracle=%.3g metal-oracle=%.3g)"
                      % (li, c[li], m[li], oracle[li], c[li] - m[li],
                         c[li] - oracle[li], m[li] - oracle[li]))
        print("ALL %d experts: max|cpu-oracle|=%.6g max|metal-oracle|=%.6g"
              % (n, max_cpu, max_metal))
    finally:
        gh.close()
    return 0


def gh_header_nbytes(gh, name):
    """Tensor byte size as the engine's gguf_open computes it (row_bytes * rows)."""
    dims, ty, _ = gh.tensors[name]
    # IQ2_XXS: 66 bytes per 256 values; row_bytes = (ne0/256)*66, rows = ne1*ne2*ne3
    if ty != 16:
        raise SystemExit("expected IQ2_XXS (type 16) gate tensor, got %d" % ty)
    rows = 1
    for x in dims[1:]:
        rows *= x
    return (dims[0] // 256) * 66 * rows


if __name__ == "__main__":
    sys.exit(main())
