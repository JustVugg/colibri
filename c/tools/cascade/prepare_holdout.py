"""Freeze new inputs/predictions before any held-out GPU execution."""
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "docs/experiments/cascade"


def main():
    destination = OUT / "heldout-plan.json"
    if destination.exists():
        raise RuntimeError("Held-out plan already frozen; do not overwrite predictions")
    original = json.loads((OUT / "serving-admission.json").read_text())
    build = json.loads((OUT / "serving-build.json").read_text())
    texts = {
        name: "".join(f"Harbor note {i}: lanterns glow beside the quiet water.\n" for i in range(count)) +
        "Using these harbor notes as background, write a calm opening to a travel journal.\n"
        for name, count in (("heldout_mid", 16), ("heldout_long", 128))}
    prompts = OUT / "heldout-prompts.json"
    prompts.write_text(json.dumps(texts, indent=2) + "\n")
    env = dict(original["environment"], SEED="73")
    plan = {
        "id": "CASCADE-Q36-G3-001", "version": 1,
        "approval": "CASCADE-AUTH-20261129-001",
        "authority": "Standing explicit user approval for autonomous development; disjoint bounded successor, not reset of prior ledger",
        "source_prior": "serving-summary.json", "procedure": "ADAPTIVE_TRANSFER_DOE G3 bounded held-out confirmation",
        "model": original["target"], "environment": env,
        "artifacts": build["artifacts"], "new_build": False,
        "workload_blocks": [{"id": name, "prompt_key": name,
            "utf8_sha256": hashlib.sha256(text.encode()).hexdigest(), "utf8_bytes": len(text.encode()),
            "native_tokens": None, "max_tokens": 32, "sample_temperature": .7, "top_p": 1.,
            "context_cap": 2048} for name, text in texts.items()],
        "held_out_dimensions": ["new semantic prompt bytes", "new history lengths", "seed73 rather than42"],
        "fixed_dimensions": ["same original Qwen3.5-9B weights/depth", "Q6_K/F32 mix",
            "prefix off", "concurrency1", "speculation off", "temperature.7/top_p1", "same compiler/executable/backend"],
        "prediction": {
            "request_rate": "Positive useful gain should persist in both new blocks; longer prefill should dilute total-request gain",
            "greedy_control": "No mechanism effect; large contrast indicates drift, not radix improvement",
            "candidate_on_sampler_fraction_request_upper_hypothesis": .30,
            "candidate_fraction_basis": "Inferred from pilot baseline sampler time and request latency reduction, not measured candidate-on fraction",
            "numeric_request_gain": None,
            "correctness": "Same emitted bytes/token hashes, counts/stops, sampler RNG calls at fixed seed; profile-on preserves the profile-off candidate trajectory"},
        "screen": {"process_order_per_block": [0, 1, 1, 0], "pairs_per_block": 2,
            "requests": ["same original short greedy warmup,8 tokens,excluded",
                         "held-out greedy control,32 tokens", "held-out full-sort sample,32 tokens"],
            "profile": 0, "scope": "trace-free native protocol, not HTTP/agent"},
        "reprofile": {"processes_per_promising_block": 1, "radix": 1, "profile": 1,
            "separate_from_screen": True, "same_request_sequence": True,
            "report": "sampler/request and sampler/decode fractions; timer overhead separately; do not sum overlapping GPU/host time"},
        "decision": {
            "correctness_failure": "HOLD immediately; retain partials, no retry",
            "capacity_or_route_failure": "HOLD, do not trim prompt/context/depth or fall back to CPU",
            "clear_loss": "Reject that workload and cancel its reprofile",
            "positive": "Advance only scoped context/seed confirmation; not full G3 shape/depth/precision coverage or G4/G5",
            "noise": "No automatic augmentation; preserve both pairs and controls"},
        "budget": {"screen_starts": 8, "profile_starts": 2, "maximum_starts": 10,
                   "maximum_total_wall_s": 900, "maximum_process_wall_s": 240,
                   "timed_gpu_families": 1, "automatic_retry": False},
        "preservation": ["prior plans/ledgers/results untouched", "installed files/models and Dory workspace untouched",
                         "no foreign process termination or display/driver changes", "desktop coexistence disclosed"],
        "open_limits": ["one recipient/hardware", "retained backend binary source revision unknown",
                        "no full-vector forward-state, API/tools/cancel/G5 qualification", "no shared production/default change"],
    }
    destination.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({"id": plan["id"], "blocks": plan["workload_blocks"],
                      "prediction": plan["prediction"], "budget": plan["budget"]}, indent=2))


if __name__ == "__main__":
    main()
