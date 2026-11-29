"""Derive held-out effects and post-change fractions without pooling workloads."""
import json
from pathlib import Path
import statistics
from run_holdout import compare

OUT = Path(__file__).resolve().parents[3] / "docs/experiments/cascade"


def main():
    plan = json.loads((OUT / "heldout-plan.json").read_text())
    screen = json.loads((OUT / "heldout-screen.json").read_text())
    profile = json.loads((OUT / "heldout-profile.json").read_text())
    ledger = json.loads((OUT / "heldout-start-ledger.json").read_text())
    assert profile["complete"]
    if not screen["complete"]:
        assert profile.get("continuation") and "CONTEXT_EXCEEDED" in screen["error"]["message"]
    assert screen["plan_sha256"] == profile["plan_sha256"]
    result = {"experiment": plan["id"], "scope": screen["scope"],
              "production_changed": False, "promoted": False, "blocks": [],
              "screen_complete": screen["complete"], "screen_failure": screen.get("error"),
              "prediction_longer_context_dilutes_gain": None,
              "context_prediction_status": "not assessed when long workload is capacity-rejected; do not reuse pilot as a substitute replicate",
              "partial_continuation": profile.get("continuation"),
              "cost": {"starts": len(ledger["attempts"]), "maximum_starts": plan["budget"]["maximum_starts"],
                       "screen_wall_s": screen["total_wall_s"], "profile_wall_s": profile["total_wall_s"],
                       "postprocessing_and_preservation_wall_s": None},
              "limits": [
                  "New contexts/prompts/seed on one Qwen3.5-9B model, not held-out architecture/hardware/precision",
                  "Same retained CUDA backend source revision remains unknown; hashes match",
                  "Native protocol, not HTTP/agent latency; desktop coexistence, not physical exclusion",
                  "Two paired process repetitions per block; no population confidence interval",
                  "Only candidate-on profiled on held-out inputs; pilot baseline fractions belong to different workloads",
                  "Decode remainder is a wall interval including forward/transport; it is not measured GPU kernel time",
                  "The CPU-sampler elimination ceiling excludes possible transfer/synchronization effects of device sampling; those are unisolated",
                  "No full-vector forward-state, cancellation/tool/API or configured G5 regression qualification"]}
    lines = ["# Held-out Qwen confirmation and candidate-on profile", "",
             "**Scoped context/prompt/seed confirmation; no production/default change.**",
             "Same pinned Qwen3.5-9B/Q6_K/F32 engine and backend, seed73 (pilot42).",
             "Two blocks were preregistered; only the 263-token block completed two AB/BA",
             "pairs. The 2,083-token block was rejected at capacity 2,048 and cancelled.",
             "Separate candidate-on profiling preserves the trace-free candidate trajectory.", "",
             "| Native prompt tokens | Paired native request-rate changes | Greedy control changes | Candidate sampler/request | Candidate sampler/decode |",
             "|---:|---|---|---:|---:|"]
    for block in plan["workload_blocks"]:
        name = block["id"]
        pairs = [p for p in screen["pairs"] if p["block"] == name]
        if len(pairs) != 2:
            result["blocks"].append({"id": name, "pairs": pairs,
                "decision": "deferred_capacity_no_retry", "observed_error": screen.get("error")})
            lines.append('| heldout_long: rejected at 2,083 | No candidate timing; cap 2,048 | cancelled | not measured | not measured |')
            continue
        profiles = [r for r in profile["runs"] if r["block"] == name]
        if not profiles:
            result["blocks"].append({"id": name, "pairs": pairs, "decision": "not_promising_profile_cancelled"})
            continue
        assert len(profiles) == 1
        post = profiles[0]
        for candidate in [r for r in screen["runs"] if r["block"] == name and r["radix"] == 1]:
            compare(candidate, post)
        assert post["profile_off_trajectory_matches"]
        sampled = post["requests"][1]
        diag = sampled["diagnostic"]
        f_request = sampled["sampler_fraction_request_wall"]
        f_decode = sampled["sampler_fraction_native_decode_wall"]
        assert 0 <= f_request <= 1 and 0 <= f_decode <= 1
        remainder = diag["decode_s"] - diag["sampler_s"]
        component = max([("native_prefill_and_setup_wall", diag["prefill_s"]),
                         ("native_decode_remainder_not_GPU_time", remainder),
                         ("sampler_wall", diag["sampler_s"])], key=lambda x: x[1])
        entry = {"id": name, "prompt_tokens": sampled["prompt_tokens"], "pairs": pairs,
                 "candidate_on_profile": {
                     "sampler_s": diag["sampler_s"], "prefill_and_setup_s": diag["prefill_s"],
                     "decode_wall_s": diag["decode_s"], "request_wall_s": sampled["wall_s"],
                     "decode_remainder_not_GPU_time_s": remainder,
                     "sampler_fraction_request": f_request, "sampler_fraction_decode": f_decode,
                     "largest_observed_wall_interval": component[0],
                     "full_sampler_elimination_request_gain_upper_pct": 100*(1/(1-f_request)-1)},
                 "prediction_check": {
                     "both_request_pairs_positive": all(p["request_rate_change_pct"] > 0 for p in pairs),
                     "candidate_fraction_below_preregistered_30pct": f_request < .30},
                 "decision": "context_seed_confirmation_only; G4/G5 and other-model coverage remain pending"}
        for flag in (0, 1):
            runs = [r for r in screen["runs"] if r["block"] == name and r["radix"] == flag]
            entry[f"radix_{flag}"] = {
                "median_sampled_wall_s": statistics.median(r["requests"][1]["wall_s"] for r in runs),
                "median_sampled_decode_tokens_s": statistics.median(r["requests"][1]["native_decode_tokens_per_s"] for r in runs),
                "median_sampled_ttft_s": statistics.median(r["requests"][1]["ttft_s"] for r in runs),
                "median_engine_peak_rss_bytes": statistics.median(r["memory"]["engine_peak_working_set_bytes"] for r in runs),
                "median_total_device_sampled_peak_bytes": statistics.median(r["memory"]["total_device_sampled_peak_used_bytes"] for r in runs)}
        result["blocks"].append(entry)
        effects = ", ".join(f'{p["request_rate_change_pct"]:+.2f}%' for p in pairs)
        controls = ", ".join(f'{p["greedy_control_change_pct"]:+.2f}%' for p in pairs)
        lines.append(f'| {sampled["prompt_tokens"]} | {effects} | {controls} | {100*f_request:.2f}% | {100*f_decode:.2f}% |')
    confirmed = [b for b in result["blocks"] if "candidate_on_profile" in b]
    if len(confirmed) == 2:
        medians = [statistics.median(p["request_rate_change_pct"] for p in b["pairs"]) for b in confirmed]
        result["prediction_longer_context_dilutes_gain"] = medians[0] > medians[1]
        result["context_prediction_status"] = "assessed within held-out blocks only"
    lines += ["", "## Residual opportunity and stopping decision", "",
              "The post-change wall decomposition is measured separately from performance",
              "pairs. Do not compare candidate-on held-out fractions with pilot baseline",
              "fractions as if they were matched workload replicates. Do not label the",
              "decode remainder as GPU duration or add overlapping CPU/GPU counters.", ""]
    for block in confirmed:
        post = block["candidate_on_profile"]
        lines.append(
            f'- {block["id"]} ({block["prompt_tokens"]} tokens): measured sampler '
            f'{post["sampler_s"]:.4f}s, prefill/setup {post["prefill_and_setup_s"]:.4f}s, '
            f'decode remainder {post["decode_remainder_not_GPU_time_s"]:.4f}s. '
            f'Full elimination of remaining sampler work has only a conditional '
            f'{post["full_sampler_elimination_request_gain_upper_pct"]:.2f}% request-gain ceiling.')
    lines += ["", "Prioritize retaining/reviewing the exact shared host mechanism and G4/G5",
              "correctness/lifecycle regression over a device-sampling rewrite. New kernel",
              "work needs an actual residual breakdown, not the total decode remainder.",
              "No new kernel, reduced precision, cache policy, offload setting or larger",
              "batch was combined in this confirmation; no interaction gain is inferred.", "",
              "## Cost, preservation and limits", "",
              f'New campaign: {len(ledger["attempts"])} starts (cap10), '
              f'{screen["total_wall_s"]:.2f}s screen + {profile["total_wall_s"]:.2f}s diagnostics.',
              "Postprocessing and preservation-check wall time are not included in those",
              "native experiment durations; no fully instrumented total developer-cost claim.",
              "The long input was rejected at2083 native tokens against cap2048. It was",
              "not trimmed/retried and its remaining starts were cancelled. One explicit",
              "partial continuation profiled only the completed263-token block; this is",
              "not a full long-context or whole-G3 pass.",
              "No build, install, model copy, retry or prior-ledger reset. Full raw native",
              "timings/pairs are retained publicly; private stderr and memory timelines",
              "are content-hashed. Every owned worker must exit before the next starts.", ""]
    lines += ["- " + limit for limit in result["limits"]]
    (OUT / "heldout-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "HELDOUT_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:13]))


if __name__ == "__main__":
    main()
