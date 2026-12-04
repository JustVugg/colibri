#!/usr/bin/env python3
"""Analyze a completed two-arm C30e capture offline; never launch an engine."""
import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import struct

from c30e_e1_dump_oracle import GGUFHeader, REPO_C, load_tables, oracle_row, parse_prefill
from c30e_e1_offline_analysis import compare_layers, compare_routes, layers, routes, sha

ARMS = ("cpu-ordinary", "metal-ordinary")
NS = 1_000_000_000
MEMORY_FIELDS = ("free", "pressure_level", "compressed_bytes", "swap_bytes", "pageins", "pageouts",
                 "rss_bytes", "physical_footprint_bytes")


def difference(ref, observed):
    if len(ref) != len(observed):
        raise ValueError("difference requires equal-length vectors")
    delta = [abs(a - b) for a, b in zip(ref, observed)]
    peak, error = max(map(abs, ref), default=0), max(delta, default=0)
    return {"lanes": len(delta), "changed": sum(x != 0 for x in delta),
            "first_index": next((i for i, x in enumerate(delta) if x), None),
            "max_abs": error, "reference_peak": peak, "normalized": error / peak if peak else None}


def f32_bytes(row):
    return struct.pack(f"<{len(row)}f", *row)


def capture_comparison(cpu, metal):
    if any(cpu[k] != metal[k] for k in ("selection", "dimensions")):
        raise ValueError("capture coordinates or dimensions differ")
    arrays = ("before", "router_x", "logits", "probs", "weights", "routed", "moe", "final")
    stages = {key: difference(cpu[key], metal[key]) for key in arrays}
    inputs = {key: f32_bytes(cpu[key]) == f32_bytes(metal[key]) for key in arrays[:5]}
    inputs["ids"] = cpu["ids"] == metal["ids"]
    batches = []
    common = cpu["batches"].keys() & metal["batches"].keys()
    keys = ("gate", "up", "activation", "down")
    vectors = {key: [[], []] for key in keys}
    for expert in sorted(common):
        a, b = cpu["batches"][expert], metal["batches"][expert]
        match = {"rows": a["rows"] == b["rows"], "q": a["q"] == b["q"]}
        for key in ("weights", "x", "d"):
            av = a[key] if key == "weights" else sum(a[key], ())
            bv = b[key] if key == "weights" else sum(b[key], ())
            match[key] = f32_bytes(av) == f32_bytes(bv)
        row_diffs = {}
        for key in keys:
            x, y = a[key][a["local_row"]], b[key][b["local_row"]]
            row_diffs[key] = difference(x, y)
            vectors[key][0].extend(x)
            vectors[key][1].extend(y)
        batches.append({"expert": expert, "cpu_rows": a["rows"], "metal_rows": b["rows"],
                        "cpu_metal_consumed": a["metal"], "metal_metal_consumed": b["metal"],
                        "all_batch_inputs_bit_match": match, "selected_row": row_diffs})
    stages.update({key: difference(*pair) for key, pair in vectors.items()})
    return {"selection": cpu["selection"], "dimensions": cpu["dimensions"],
            "cpu_ids": cpu["ids"], "metal_ids": metal["ids"], "cpu_weights": cpu["weights"],
            "metal_weights": metal["weights"], "input_bit_matches": inputs,
            "all_batch_inputs_match": len(common) == len(cpu["ids"]) == len(metal["ids"])
            and all(all(b["all_batch_inputs_bit_match"].values()) for b in batches),
            "selected_row_stages": stages, "batches": batches}


def oracle_comparison(captures, gguf):
    d, i, e, _ = captures[0]["dimensions"]
    layer = captures[0]["selection"][1]
    grid, signs = load_tables(REPO_C / "ggml_grids.h")
    nu = (d // 8 + 4) * 2.0 ** -24  # same diagnostic envelope as --prefill
    gamma = nu / (1 - nu)
    out = {}
    gh = GGUFHeader(gguf)
    try:
        for arm, capture in zip(ARMS, captures):
            batches = capture["batches"]
            routed = [math.fsum(b["weights"][b["local_row"]] * b["down"][b["local_row"]][j]
                                for b in batches.values()) for j in range(d)]
            residual = struct.unpack(f"<{d}f", f32_bytes(
                [a + b for a, b in zip(capture["before"], capture["moe"])]))
            out[arm] = {"routed_double_reference": difference(routed, capture["routed"]),
                        "residual_rounded_add": difference(residual, capture["final"])}
            for matrix in ("gate", "up"):
                name = f"blk.{layer}.ffn_{matrix}_exps.weight"
                offset, dims, ty = gh.absolute_offset(name)
                if dims != [d, i, e] or ty != 16:
                    raise ValueError(f"{name}: mismatched tensor dimensions or quant type")
                size = d // 256 * 66 * i
                details, reference, observed = [], [], []
                for expert, batch in batches.items():
                    weights = gh.read(offset + expert * size, size)
                    for r, token_row in enumerate(batch["rows"]):
                        magnitude = []
                        expected = oracle_row(weights, batch["q"][r], batch["d"][r],
                                              d, i, grid, signs, magnitude)
                        measured = batch[matrix][r]
                        if not all(math.isfinite(x) for x in expected):
                            raise ValueError(f"{name}: non-finite reference output")
                        reference.extend(expected)
                        observed.extend(measured)
                        details.append({"expert": expert, "token_row": token_row,
                                        **difference(expected, measured),
                                        "outliers": sum(abs(a - b) > gamma * s
                                                        for a, b, s in zip(expected, measured, magnitude))})
                out[arm][matrix] = {**difference(reference, observed),
                                    "outliers": sum(x["outliers"] for x in details),
                                    "worst_row_normalized": max((x["normalized"] for x in details
                                                                if x["normalized"] is not None), default=None),
                                    "rows": details}
    finally:
        gh.close()
    return out


def timeline(events, arm, pid):
    metadata = [r for r in events if r["kind"] == "phase" and "engine_monotonic_ns" in r]
    engine_times = [r["engine_monotonic_ns"] for r in metadata]
    names = [r["phase"] for r in metadata]
    if names != ["loading", "registration", "registered", "prefill", "prefill_complete", "teardown"]:
        raise ValueError(f"{arm}: invalid engine phase coverage")
    if engine_times != sorted(set(engine_times)) or any(
            r["target_pid"] != pid or r["monotonic_ns"] < r["engine_monotonic_ns"] for r in metadata):
        raise ValueError(f"{arm}: incompatible engine clock or identity")
    origin = engine_times[0]
    samples = []
    for event in events:
        if event["kind"] != "sample":
            continue
        if event["arm"] != arm or event["target_pid"] not in (None, pid):
            raise ValueError(f"{arm}: unexpected memory sample identity")
        timestamp = event["monotonic_ns"]
        slot = bisect_right(engine_times, timestamp) - 1
        phase = (event["phase"] if event["phase"] in ("baseline", "recovery")
                 else names[slot] if slot >= 0 else "pre_engine")
        metrics = {**event["host"], **event["group_totals"]}
        samples.append({"monotonic_ns": timestamp, "relative_s": (timestamp - origin) / NS,
                        "phase": phase, "observer_phase": event["phase"],
                        "processes": event["processes"],
                        **{key: metrics[key] for key in MEMORY_FIELDS}})

    def summarize(rows):
        if not rows:
            return {"n": 0}
        first, last = rows[0], rows[-1]
        duration = (last["monotonic_ns"] - first["monotonic_ns"]) / NS
        delta = {k: last[k] - first[k] for k in MEMORY_FIELDS
                 if first[k] is not None and last[k] is not None}
        return {"n": len(rows), "first": first, "last": last, "span_s": duration,
                "delta": delta, "min_free": min(s["free"] for s in rows),
                "per_s": {k: delta[k] / duration for k in ("pageins", "pageouts", "compressed_bytes")
                          if k in delta and duration},
                "largest_gap_ms": max(((b["monotonic_ns"] - a["monotonic_ns"]) / 1e6
                                      for a, b in zip(rows, rows[1:])), default=None)}

    summary = events[-1]
    if summary["kind"] != "summary" or summary["samples"] != len(samples):
        raise ValueError(f"{arm}: incomplete observer summary")
    phases = {name: summarize([s for s in samples if s["phase"] == name])
              for name in ["baseline", "pre_engine", *names, "recovery"]}
    before_reg = max((s for s in samples if s["monotonic_ns"] < engine_times[1]),
                     key=lambda s: s["monotonic_ns"])
    after_reg = min((s for s in samples if s["monotonic_ns"] >= engine_times[2]),
                    key=lambda s: s["monotonic_ns"])
    return {"engine_markers": [{"phase": r["phase"], "relative_s": (t - origin) / NS,
                                "allocator_bytes": r["metal_allocated_bytes"],
                                "receipt_lag_ms": (r["monotonic_ns"] - t) / 1e6}
                               for t, r in zip(engine_times, metadata)],
            "registration_bracket": summarize([before_reg, after_reg]),
            "samples_by_phase": phases, "samples": samples, "observer": summary,
            "active_observer_one_core_pct": 100 * summary["active_observer_cpu_ns"] / summary["active_elapsed_ns"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True,
                        help="preflight provenance with the verified GGUF identity")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    manifest = run / "comparison-result.json"
    result = json.loads(manifest.read_text())
    provenance = json.loads(args.provenance.read_text())
    gguf = Path(provenance["model"])
    stat = gguf.stat()
    if (stat.st_ino, stat.st_size, stat.st_mtime_ns) != (
            provenance["model_inode"], provenance["model_bytes"], provenance["model_mtime_ns"]):
        raise ValueError("verified GGUF identity changed")
    if result["outcome"] != "completed" or set(result["arms"]) != set(ARMS):
        raise ValueError("expected a completed CPU/Metal prefill-only run")
    for arm in ARMS:
        item = result["arms"][arm]
        if not item["backend_verified"] or not all(item["backend_checks"].values()):
            raise ValueError(f"{arm}: backend or coverage checks failed")
        if not all(sha(run / f"{arm}.{suffix}") == info["sha256"]
                   for suffix, info in item["files"].items()):
            raise ValueError(f"{arm}: raw artifact hash mismatch")
    captures = [parse_prefill(run / f"{arm}.prefill-op") for arm in ARMS]
    frames = [layers(run / f"{arm}.layers") for arm in ARMS]
    for capture, frame in zip(captures, frames):
        rows, data = frame[0]
        width = capture["dimensions"][0] * 4
        if (capture["selection"] != (0, 0, 0, 8) or rows != 8 or set(frame) != {0} or
                f32_bytes(capture["before"]) != data[width:2 * width] or
                f32_bytes(capture["final"]) != data[2 * width:3 * width]):
            raise ValueError("capture residuals and position-0 layer frame disagree")
    report = {"manifest_sha256": sha(manifest), "provenance_sha256": sha(args.provenance),
              "gguf_sha256_from_preflight": provenance["model_sha256"],
              "script_sha256": sha(Path(__file__)), "capture": capture_comparison(*captures),
              "oracle": oracle_comparison(captures, gguf), "layer_frames": compare_layers(*frames),
              "routing": compare_routes(*(routes(run / f"{arm}.routes") for arm in ARMS)),
              "memory": {arm: timeline([json.loads(line) for line in
                                       (run / f"{arm}.memory.jsonl").read_text().splitlines()],
                                       arm, result["arms"][arm]["pid"]) for arm in ARMS}}
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
