"""Per-workload model evidence, without pooling histories or claiming deployment."""
import json
import math
from pathlib import Path
import statistics

OUT = Path(__file__).resolve().parents[3] / "docs/experiments/cascade"


def median(values):
    return statistics.median(list(values))

def empirical_p95(values):
    values = sorted(values)
    return values[math.ceil(.95 * len(values)) - 1] if values else None


def main():
    diagnostic = json.loads((OUT / "serving-diagnostic.json").read_text())
    screen = json.loads((OUT / "serving-screen.json").read_text())
    assert diagnostic["complete"] and screen["complete"] and not screen.get("error")
    clock = json.loads((OUT / "clock-overhead.json").read_text())
    build = json.loads((OUT / "serving-build.json").read_text())
    ledger = json.loads((OUT / "serving-start-ledger.json").read_text())
    report = {"experiment": screen["experiment"], "scope": screen["measurement_scope"],
              "production_changed": False, "promoted": False, "aggregate_model_gain": None,
              "G2": "bounded native sampled-serving screen; not G3-G5 or reviewed integration",
              "correctness": "Paired exact emitted bytes, token hashes/counts, prompt counts, stop/limit and sampler RNG call counts",
              "rng_state_limit": "No extra final libc rand probe; exact seeded trajectory and sampler draw counts, not an independent RNG-state dump",
              "backend_provenance": build["backend_provenance"],
              "blocks": [], "cost": {
                  "starts_including_failed_setup": len(ledger["attempts"]),
                  "diagnostic_wall_s": diagnostic["total_wall_seconds"],
                  "screen_wall_s": screen["total_wall_seconds"],
                  "failed_setup_wall_s": json.loads((OUT / "serving-diagnostic-setup-rejected.json").read_text())["total_wall_seconds"],
                  "build_total_wall_s": build["total_build_seconds"],
                  "observed_prior_compile_oracle_s_rounded": build.get("observed_prior_compile_oracle_seconds_rounded")}}
    lines = ["# Qwen native-serving transfer result", "",
             "**Bounded cross-model evidence only; production remains unchanged.**",
             "Target Qwen3.5-9B Q6_K/F32 via the qwen36 engine, RTX5080.",
             "One same-build default-off/on sorting factor, two distinct prompt blocks.",
             "Each block has two balanced fresh-process pairs; diagnostic timing is not",
             "pooled with trace-free screening. All loaded DLL/runtime hashes were checked.", "",
             "| Native prompt tokens | Baseline sampler/request fraction | Baseline decode tok/s | Candidate decode tok/s | Request-rate paired changes | Greedy control paired changes |",
             "|---:|---:|---:|---:|---|---|"]
    for block in ("short", "long"):
        baseline_diag = next(r for r in diagnostic["runs"] if r["block"] == block)
        base = baseline_diag["requests"][1]
        pairs = [p for p in screen["complete_pairs"] if p["block"] == block]
        assert len(pairs) == 2 and all(p["exact_outputs_and_rng_calls"] for p in pairs)
        by_flag = {flag: [r for r in screen["runs"] if r["block"] == block and r["radix"] == flag]
                   for flag in (0, 1)}
        summaries = {}
        for flag, runs in by_flag.items():
            assert len(runs) == 2 and all(r["owned_process_exited"] and r["exit_code"] == 0 for r in runs)
            assert all(r["requests"][1]["diagnostic"]["profile"] == 0 for r in runs)
            intervals = [v for r in runs for v in r["requests"][1]["inter_DATA_s"]]
            summaries[str(flag)] = {
                "median_load_s": median(r["load_s"] for r in runs),
                "median_sampled_decode_tokens_s": median(r["requests"][1]["native_decode_tokens_per_s"] for r in runs),
                "median_sampled_request_tokens_s": median(r["requests"][1]["emitted_tokens_per_total_wall_s"] for r in runs),
                "median_sampled_ttft_s": median(r["requests"][1]["ttft_s"] for r in runs),
                "median_sampled_wall_s": median(r["requests"][1]["wall_s"] for r in runs),
                "empirical_sampled_request_p95_s_n2": empirical_p95(r["requests"][1]["wall_s"] for r in runs),
                "median_inter_DATA_s": median(intervals),
                "empirical_inter_DATA_p95_s": empirical_p95(intervals),
                "inter_DATA_count": len(intervals),
                "median_native_prefill_processing_tokens_s": median(r["requests"][1]["prefill_tokens_per_s"] for r in runs),
                "median_engine_peak_working_set_bytes": median(r["memory"]["engine_peak_working_set_bytes"] for r in runs),
                "median_engine_sampled_peak_private_bytes": median(r["memory"]["engine_sampled_peak_private_bytes"] for r in runs),
                "median_total_gpu_sampled_peak_used_bytes": median(r["memory"]["total_device_sampled_peak_used_bytes"] for r in runs)}
        effects = [p["sampled_request_rate_change_pct"] for p in pairs]
        controls = [p["greedy_control_rate_change_pct"] for p in pairs]
        entry = {"block": block, "prompt_tokens": base["prompt_tokens"],
                 "baseline_sampler_fraction_request": base["sampler_fraction_request_wall"],
                 "baseline_sampler_fraction_decode": base["sampler_fraction_native_decode_wall"],
                 "estimated_clock_pair_overhead_s": clock["upper_mean_pair_s"],
                 "estimated_total_clock_overhead_s": base["diagnostic"]["calls"] * clock["upper_mean_pair_s"],
                 "same_build_request_rate_changes_pct": effects,
                 "median_pair_request_rate_change_pct": median(effects),
                 "greedy_control_changes_pct": controls, "summaries_by_radix_flag": summaries,
                 "decision": "promising_requires_held_out_confirmation" if min(effects) > 0 else "revise_or_reject",
                 "confidence": "two pairs per workload, no population confidence interval"}
        report["blocks"].append(entry)
        lines.append(f'| {entry["prompt_tokens"]} | {100*entry["baseline_sampler_fraction_request"]:.2f}% | '
                     f'{summaries["0"]["median_sampled_decode_tokens_s"]:.2f} | '
                     f'{summaries["1"]["median_sampled_decode_tokens_s"]:.2f} | '
                     + ", ".join(f"{e:+.2f}%" for e in effects) + " | "
                     + ", ".join(f"{e:+.2f}%" for e in controls) + " |")
    report["limitations"] = [
        "One recipient/model/hardware/quantisation, full-sort sampled regime only; no universal nucleus gain",
        "Native protocol latency, not HTTP/OpenCode/full-agent latency; public synthetic prompt bytes are fixed",
        "Desktop left active, no physical GPU exclusion; greedy controls diagnose but cannot eliminate drift",
        "Retained backend source revision unknown; this is not a freshly compiled integration-base CUDA backend",
        "No full-vector forward-state comparison or task-quality/tool/cancellation/API regression in this trial",
        "Prefill interval wraps q36_serve_start, including native tokenization/setup, not pure GPU prefill kernel time",
        "Native decode tok/s includes sampling; inter-DATA intervals are not guaranteed individual token ITLs",
        "Request empirical p95 has only two observations per arm; inter-DATA intervals are correlated, not independent population-tail samples",
        "Load time is fresh-process startup with warm OS/file/driver caches, not a controlled cold-cache or power-cold measurement",
        "GPU used memory is device-wide and sampled at nominal50ms; exact process VRAM allocation peak unmeasured",
        "Peak RSS is the engine working-set high-water; private bytes are sampled, no helper children expected",
        "Unknown aggregate workload weights and other models: no aggregate gain or saved engineering-hours claimed",
        "Configured full-suite G5, held-out G3 and retained shared implementation G4 are pending"]
    lines += ["", "## Latency, setup and memory", "",
              "Medians across two processes per arm; request p95 is empirical with n=2.",
              "Process startup uses warm OS/driver caches. GPU memory includes desktop allocations.", "",
              "| Prompt tokens | Radix | Startup s | TTFT ms | Request p95 s | Native prefill processing tok/s | Engine peak RSS MiB | Sampled total GPU used MiB |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for block in report["blocks"]:
        for flag, s in block["summaries_by_radix_flag"].items():
            lines.append(f'| {block["prompt_tokens"]} | {flag} | {s["median_load_s"]:.3f} | '
                         f'{1000*s["median_sampled_ttft_s"]:.2f} | '
                         f'{s["empirical_sampled_request_p95_s_n2"]:.3f} | '
                         f'{s["median_native_prefill_processing_tokens_s"]:.1f} | '
                         f'{s["median_engine_peak_working_set_bytes"]/2**20:.1f} | '
                         f'{s["median_total_gpu_sampled_peak_used_bytes"]/2**20:.1f} |')
    lines += ["", "## Preservation, cost and failures", "",
              "All four complete pairs agree on emitted output hashes, sampled token hashes,",
              "generated/prompt counts, limit/stop behavior and sampler RNG draw counts.",
              "Weights, model depth, context cap, prefix policy, seed and loaded backend",
              "remain matched. This is not an independent final RNG-state or full-vector",
              "forward comparison. Original/ref and candidate sampler oracles passed",
              "1612 draws each with the serving compiler flags.", "",
              f'Cost: {report["cost"]["starts_including_failed_setup"]} total starts including one rejected setup;',
              f'diagnostic wall {report["cost"]["diagnostic_wall_s"]:.2f}s, '
              f'screen wall {report["cost"]["screen_wall_s"]:.2f}s.',
              "Build/setup total was not fully instrumented; observed compiler/oracle",
              "commands sum113.91s (rounded), separately from finalization. No sum of",
              "overlapping host/GPU timing is presented as an end-to-end speedup.", "",
              "Failures retained: CP1252 staging decode, cmd setup quoting and missing",
              "CUDA profiler header blocked fresh backend building. Private copies of",
              "the retained reference backend/runtime were selected and hashes verified.",
              "An initial launch omitted COLI_CUDA=1; activation guard rejected it after",
              "warmup with zero measured requests. The version2 plan explicitly allowed",
              "one setup-replacement start, retaining that negative record.", "",
              "## Limits and next action", ""]
    lines += ["- " + item for item in report["limitations"]]
    lines += ["", "Next: held-out prompt/context and a second source-compatible Qwen3 model",
              "only if these gains justify cost. Then shared default-off source integration",
              "and configured G4/G5 regression before review/promotion. Do not add these",
              "gains to Dory's historical percentages. Rollback remains NO_CHANGE: installed",
              "runtime/configuration and Dory source were not edited."]
    (OUT / "serving-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "SERVING_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:15]))


if __name__ == "__main__":
    main()
