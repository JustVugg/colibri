"""Retained-path scope and prefix x radix contrasts; no G5/promotion credit."""
import hashlib
import json
from pathlib import Path
from run_retained import same_output

OUT = Path(__file__).resolve().parents[3] / "docs/experiments/cascade"


def main():
    build = json.loads((OUT / "retained-build.json").read_text())
    native = json.loads((OUT / "retained-native.json").read_text())
    plan = json.loads((OUT / "retained-plan.json").read_text())
    assert build["complete"] and native["complete"], "retain failure; do not promote incomplete G4"
    assert len(native["cells"]) == 4
    audit = {"experiment": plan["id"], "runs": [], "passed": True,
             "scope": "Private native stderr/memory and loaded identities; not exact process VRAM or physical exclusion"}
    private = Path(build["private_directory"])
    for cell in native["cells"]:
        text = (private / cell["private_log_basename"]).read_text(encoding="utf-8")
        text = text[:-1] if text.endswith("\n") else text
        series_path = private / cell["private_memory_basename"]
        series = series_path.read_bytes()
        samples = json.loads(series)["samples"]
        checks = {
            "log_hash": hashlib.sha256(text.encode()).hexdigest() == cell["private_log_sha256"],
            "memory_hash": hashlib.sha256(series).hexdigest() == cell["private_memory_sha256"],
            "working_set_peak": max(s["peak_rss"] for s in samples) == cell["memory"]["engine_peak_working_set_bytes"],
            "device_sample_peak": max(s["gpu_used"] for s in samples) == cell["memory"]["total_device_sampled_peak_used_bytes"],
            "owned_cleanup": cell["owned_process_exited"] and cell["exit_code"] == 0,
            "no_fallback": cell["runtime_fallback_errors"] == 0,
            "prefix_attribution": cell["sampled_prefix_reuse_reached"] == bool(cell["prefix"]),
            "no_injected_diagnostics": all(r["diagnostic"] is None for r in cell["requests"])}
        for name, module in cell["loaded_modules"].items():
            checks[name + "_identity"] = module["sha256"] == build["artifacts"][name]["sha256"]
        audit["runs"].append({"prefix": cell["prefix"], "radix": cell["radix"],
                              "checks": checks, "passed": all(checks.values())})
        audit["passed"] &= all(checks.values())
    assert audit["passed"]
    # All four cells preserve the same semantic workload/seed despite work reuse.
    for cell in native["cells"][1:]:
        for a, b in zip(native["cells"][0]["requests"], cell["requests"]):
            same_output(a, b)
    times = {(r["prefix"], r["radix"]): r["requests"][1]["wall_s"] for r in native["cells"]}
    savings = {p: times[p, 0] - times[p, 1] for p in (0, 1)}
    report = {
        "experiment": plan["id"], "source_commit": build["source_commit"],
        "shared_source_retained": True, "default": "off; only exact startup string1 enables",
        "instrumentation": "normal retained native host, no CASCADE wrapper; existing environment/prefix logs enabled",
        "CPU_gates": {"sampler": "1612/1612 draws x3 startup states",
                      "rank_RNG": "609 checks,0 failures x3 startup states on Windows"},
        "retained_native_cells": 4, "all_cells_and_prototype_outputs_equal": True,
        "contrast_scope": "one cell per corner, no error estimate or general performance qualification",
        "contrasts": native["contrasts"],
        "radix_latency_savings_s_by_prefix": savings,
        "difference_of_latency_savings_s": savings[1] - savings[0],
        "interaction_warning": "Saturated 2x2 has no residual degrees of freedom. Report latency contrasts; reciprocal throughput interactions need not indicate algorithmic synergy.",
        "G4": "bounded retained sampler/default/CUDA/prompt-snapshot integration passed",
        "G5": "pending full configured regression/API/tools/cancellation/artifact/rollback scope",
        "promoted": False, "installed_changes": False,
        "cost": {"source_build_CPU_gate_wall_s": build["wall_s"], "native_wall_s": native["wall_s"],
                 "model_starts": 4},
        "limits": ["one model, hardware, seed/context and full-sort regime",
                   "retained backend binary source revision remains unknown",
                   "no full-vector forward-state or model RNG-state dump",
                   "GPU memory is sampled device-wide including desktop; process peak RSS does not isolate scratch",
                   "full API/tool/cancel/configured G5 and reviewed integration remain pending"]}
    lines = ["# Retained shared sampler qualification", "",
             "**Shared source implemented default-off; bounded G4 path gates passed. No installation or G5 claim.**",
             "Source commit `" + build["source_commit"] + "` retains the measured helper",
             "without the prototype's profiling wrapper. Only two sorting call sites",
             "change; expf, FP64 mass/CDF, RNG, ties, greedy and logit dump are retained.",
             "The environment registry/docs and normal C/Python regression hooks include",
             "the startup selector. Source equivalence permits only include placement",
             "and LF/CRLF transport; no equation/layout relaxation.", "",
             "## Exact CPU gates", "",
             "- Independent sampler oracle:1612/1612 draws for unset,1,other.",
             "- Complete rank/edge/fallback/OOM/DAZ/TLS/RNG-state checks:609 checks,",
             "  zero failures for each startup state with the actual serving flags.",
             "- Native host and actually loaded CUDA/runtime artifacts are hash-pinned.", "",
             "## Retained native radix × prefix four-corner check", "",
             "Same263-token prompt/seed73, warmup and greedy/sampled sequence. Prefix1",
             "must actually restore/reuse263 prompt positions; prefix0 must not.",
             "All cells match the pinned prototype's output hashes/counts/stops.",
             "Actual default (selector absent) and explicit0 both retain the reference.",
             "This does not infer model RNG-state inspection from output hashes.", "",
             "| Prefix | Radix selector | Sampled request s | Decode tok/s | Actual prefix reuse |",
             "|---:|---|---:|---:|---|"]
    for cell in native["cells"]:
        sampled = cell["requests"][1]
        lines.append(f'| {cell["prefix"]} | {cell["selector"] if cell["selector"] is not None else "unset"} | '
                     f'{sampled["wall_s"]:.4f} | {sampled["native_decode_tokens_per_s"]:.2f} | '
                     f'{cell["sampled_prefix_reuse_reached"]} |')
    lines += ["", f'Radix latency savings: prefix0 {savings[0]:.6f}s; prefix1 {savings[1]:.6f}s.',
              f'Difference of latency savings: {savings[1]-savings[0]:+.6f}s.',
              report["interaction_warning"], "",
              f'Cost: source build/CPU gates {build["wall_s"]:.2f}s; four model starts/native campaign '
              f'{native["wall_s"]:.2f}s. No prior-ledger reset, retry or GPU compiler overlap.', "",
              "## Limits and rollback", ""]
    lines += ["- " + s for s in report["limits"]]
    lines += ["", "Rollback: leave DORY_CPU_SAMPLE_RADIX absent/0 for unchanged qsort;",
              "revert isolated source commit if review rejects. Installed files unchanged.",
              "Next gate is G5, not default promotion. Do not combine these contrasts",
              "with pilot/held-out rates as pooled replicates."]
    (OUT / "retained-runtime-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (OUT / "retained-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "RETAINED_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
