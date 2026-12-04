#!/usr/bin/env python3
"""Offline C30e four-arm trace analysis. Never loads weights or runs inference.

Raw traces and output remain outside Git. Layer frames are (int32 pos, int32 S)
then 40 layers x 3 stages x 2048 float32 values. The recorded row is row zero,
including during prefill and S=2 verification. Router keys use kv_len + row;
for controlled reject retain only row 0 of the S=2 verify. The operation dump
is overwritten by each qualifying invocation and has no position field; it
cannot establish the first operation difference of the entire run.
"""
import argparse
import hashlib
import itertools
import json
import math
import re
import struct
from pathlib import Path

from c30e_e1_dump_oracle import parse_dump
from c30e_e1_state_compare import load as load_state

ARMS = ("cpu-ordinary", "metal-ordinary", "cpu-reject", "metal-reject")
STAGES = ("sublayer", "post_sublayer", "post_moe")
D, NL, NSTAGE = 2048, 40, 3
FRAME_BYTES = NL * NSTAGE * D * 4


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def layers(path):
    frames = {}
    with path.open("rb") as f:
        while header := f.read(8):
            if len(header) != 8:
                raise ValueError(f"short layer header: {path}")
            pos, rows = struct.unpack("<ii", header)
            data = f.read(FRAME_BYTES)
            if len(data) != FRAME_BYTES or pos in frames:
                raise ValueError(f"bad or duplicate layer frame: {path} pos={pos}")
            frames[pos] = (rows, data)
    return frames


def compare_layers(a, b):
    result = {"missing_positions": sorted(set(a) ^ set(b)), "frames": []}
    for pos in sorted(set(a) & set(b)):
        ra, ba = a[pos]
        rb, bb = b[pos]
        frame = {"pos": pos, "rows": [ra, rb], "first_difference": None,
                 "max_abs_diff": 0.0, "stages": []}
        for i in range(NL * NSTAGE):
            start, end = i * D * 4, (i + 1) * D * 4
            x, y = ba[start:end], bb[start:end]
            if x == y:
                continue
            av, bv = struct.unpack("<2048f", x), struct.unpack("<2048f", y)
            if not all(math.isfinite(v) for v in itertools.chain(av, bv)):
                raise ValueError("non-finite layer value")
            delta = [abs(u - v) for u, v in zip(av, bv)]
            row = {"layer": i // NSTAGE, "stage": STAGES[i % NSTAGE],
                   "max_abs_diff": max(delta), "changed": sum(v != 0 for v in delta)}
            if frame["first_difference"] is None:
                frame["first_difference"] = row
            frame["max_abs_diff"] = max(frame["max_abs_diff"], row["max_abs_diff"])
            frame["stages"].append(row)
        result["frames"].append(frame)
    return result


def routes(path):
    out = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        base, rows, row, layer = map(int, parts[:4])
        if rows == 2 and row == 1:  # discarded speculative row, not settled path
            continue
        key = (base + row, layer)
        if key in out:
            raise ValueError(f"duplicate logical route {key} in {path}")
        out[key] = [(int(x.split(":")[0]), float(x.split(":")[1]))
                    for x in parts[4:]]
    return out


def compare_routes(a, b):
    diffs = []
    weight_rows, max_weight_delta = 0, 0.0
    ordered_pair_rows = rank_weight_rows = 0
    first_pair = None
    for key in sorted(set(a) & set(b)):
        aa, bb = a[key], b[key]
        ids_a, ids_b = [x[0] for x in aa], [x[0] for x in bb]
        if aa != bb:
            ordered_pair_rows += 1
            if first_pair is None:
                first_pair = {"pos": key[0], "layer": key[1], "a": aa, "b": bb}
        rank_weight_rows += [w for _, w in aa] != [w for _, w in bb]
        wa, wb = dict(aa), dict(bb)
        ds = [abs(wa[i] - wb[i]) for i in set(wa) & set(wb)]
        if any(ds):
            weight_rows += 1
            max_weight_delta = max(max_weight_delta, max(ds))
        if ids_a != ids_b:
            diffs.append({"pos": key[0], "layer": key[1],
                          "ordered_ids_differ": True, "set_differs": set(ids_a) != set(ids_b),
                          "a": ids_a, "b": ids_b})
    changed_sets = [d for d in diffs if d["set_differs"]]
    return {"missing_keys": len(set(a) ^ set(b)), "matched": len(set(a) & set(b)),
            "ordered_differences": len(diffs), "set_differences": len(changed_sets),
            "ordered_expert_weight_pair_differences": ordered_pair_rows,
            "rank_weight_differences": rank_weight_rows,
            "first_ordered_pair": first_pair,
            "rows_with_shared_expert_weight_differences": weight_rows,
            "max_shared_expert_weight_difference": max_weight_delta,
            "first_ordered": diffs[:1], "first_set": changed_sets[:1],
            "by_position": {str(pos): sum(d["pos"] == pos for d in changed_sets)
                            for pos in sorted({d["pos"] for d in changed_sets})}}


def tokens(path):
    out = {}
    for line in path.read_text().splitlines():
        p, first, fval, second, sval, margin = line.split()
        if int(p) in out:
            raise ValueError(f"duplicate token position {p}: {path}")
        out[int(p)] = {"top1": int(first), "logit1": float(fval), "top2": int(second),
                       "logit2": float(sval), "margin": float(margin)}
    return out


def compare_tokens(a, b):
    rows = []
    for pos in sorted(set(a) & set(b)):
        aa, bb = a[pos], b[pos]
        la = {aa["top1"]: aa["logit1"], aa["top2"]: aa["logit2"]}
        lb = {bb["top1"]: bb["logit1"], bb["top2"]: bb["logit2"]}
        rows.append({"pos": pos, "a": aa, "b": bb,
                     "matched_top2_logits": {str(k): lb[k] - la[k]
                                             for k in sorted(set(la) & set(lb))}})
    return {"missing_positions": sorted(set(a) ^ set(b)),
            "top1_changes": [r for r in rows if r["a"]["top1"] != r["b"]["top1"]],
            "rows": rows}


def op_compare(a, b):
    x, y = parse_dump(a, D, 512), parse_dump(b, D, 512)
    result = {"expert_ids_equal": x["ids"] == y["ids"], "n": [x["n"], y["n"]]}
    for key in ("x", "q", "d", "gu", "h", "y"):
        aa, bb = x[key], y[key]
        diffs = [(i, abs(u-v)) for i, (u, v) in enumerate(zip(aa, bb)) if u != v]
        result[key] = {"lengths": [len(aa), len(bb)], "changed": len(diffs),
                       "first_index": diffs[0][0] if diffs else None,
                       "max_abs_diff": max((v for _, v in diffs), default=0)}
    return result


def state_numeric(a, b, a_reject, b_reject):
    x, y = load_state(a), load_state(b)
    def settled(trace, reject):
        out = {}
        for (event, pos, layer, kind), vals in trace["values"].items():
            if event == "forward" and not (reject and pos == 34):
                out[(event, pos, layer, kind)] = vals
            elif reject and event == "controlled_reject" and pos == 34:
                out[("forward", pos, layer, kind)] = vals
        return out
    xv, yv = settled(x, a_reject), settled(y, b_reject)
    changes = []
    for key in sorted(set(xv) & set(yv), key=lambda k: (k[1], k[0], k[2], k[3])):
        av, bv = xv[key], yv[key]
        if av != bv:
            changes.append({"event": key[0], "pos": key[1], "layer": key[2], "kind": key[3],
                            "max_abs_diff": max(abs(u-v) for u, v in zip(av, bv))})
    return {"selection": "forward except controlled_reject at position 34 on reject arms",
            "missing_keys": len(set(xv) ^ set(yv)),
            "issues": [x["issues"], y["issues"]], "different": len(changes),
            "first": changes[:1], "changes": changes}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--historical-dir", type=Path,
                    help="preserved first-divergence logs and token traces")
    ap.add_argument("--out", required=True, type=Path, help="new output JSON; never overwritten")
    args = ap.parse_args()
    run = args.run_dir
    manifest = json.loads((run / "comparison-result.json").read_text())
    for arm in ARMS:
        for kind, info in manifest["arms"][arm]["files"].items():
            p = run / f"{arm}.{kind}"
            if info["sha256"] and sha(p) != info["sha256"]:
                raise ValueError(f"provenance mismatch: {p}")
    data = {arm: {"layers": layers(run / f"{arm}.layers"),
                  "routes": routes(run / f"{arm}.routes"),
                  "tokens": tokens(run / f"{arm}.tokens")} for arm in ARMS}
    result = {"selection": __doc__, "input_manifest_sha256": sha(run / "comparison-result.json"),
              "script_sha256": sha(Path(__file__)), "arms": {}, "pairs": {}}
    for arm in ARMS:
        log = (run / f"{arm}.log").read_text()
        nll = re.search(r"TF-NLL: ([\d.]+) nats/token over (\d+) tokens \| ppl = ([\d.]+)", log)
        if not nll:
            raise ValueError(f"missing TF-NLL: {arm}")
        result["arms"][arm] = {"nll": float(nll[1]), "nll_tokens": int(nll[2]),
                               "ppl": float(nll[3]), "token_positions": len(data[arm]["tokens"]),
                               "layer_frames": len(data[arm]["layers"]),
                               "route_rows": len(data[arm]["routes"])}
    for a, b in itertools.combinations(ARMS, 2):
        key = a + "--" + b
        result["pairs"][key] = {
            "layers": compare_layers(data[a]["layers"], data[b]["layers"]),
            "routes": compare_routes(data[a]["routes"], data[b]["routes"]),
            "tokens": compare_tokens(data[a]["tokens"], data[b]["tokens"]),
            "operation_dump": op_compare(run / f"{a}.ops", run / f"{b}.ops"),
            "numeric": state_numeric(run / f"{a}.numeric", run / f"{b}.numeric",
                                     a.endswith("reject"), b.endswith("reject")),
        }
    if args.historical_dir:
        hist = args.historical_dir
        result["historical"] = {}
        for stem in ("v9-metal-ordinary", "v9-metal-reject", "v9-metal-batch-reject"):
            lp, tp = hist / f"{stem}.log", hist / f"{stem}.tokens"
            lines = lp.read_text().splitlines()
            result["historical"][stem] = {
                "log_sha256": sha(lp), "tokens_sha256": sha(tp),
                "reports": [line for line in lines if "c30e-e1-iq2" in line or
                            "IQ2 expert path" in line or "TF-NLL:" in line],
                "position36": tokens(tp).get(36),
                "tokens_identical_to_current_metal_reject":
                    tp.read_bytes() == (run / "metal-reject.tokens").read_bytes(),
            }
        p = hist / "v10-metal-reject.log"
        result["historical"]["v10-metal-reject"] = {
            "log_sha256": sha(p),
            "reports": [line for line in p.read_text().splitlines()
                        if "c30e-e1-iq2" in line or "IQ2 expert path" in line],
        }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(f"analysis={args.out} pairs={len(result['pairs'])}")


if __name__ == "__main__":
    main()
