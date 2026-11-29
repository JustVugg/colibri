#!/usr/bin/env python3
"""Summarize C30a rows without accepting invalid cache-reused decode samples."""
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent
source = here / os.environ.get("C30_RESULT", "phaseC30_worker_topology.jsonl")
rows = [json.loads(line) for line in source.read_text().splitlines() if line]
by_arm = defaultdict(dict)
for row in rows:
    by_arm[row["arm"]][row["phase"]] = row
out = {"arms": {}, "valid_decode_arms": []}
for arm, phases in by_arm.items():
    seed, dec = phases.get("seed_prefill"), phases.get("repeat_decode")
    record = {}
    if seed:
        t = seed["timings"]
        record["seed"] = {"prompt_tokens": t.get("prompt_tokens"), "prefill_s": t.get("prefill_s"),
                          "prefill_attention_s": t.get("prefill_attention_s"),
                          "prefill_deltanet_s": t.get("prefill_deltanet_s"),
                          "prefill_moe_s": t.get("prefill_moe_s")}
    if dec:
        t = dec["timings"]
        n = t.get("decode_engine_tokens") or 0
        # The original client-side boolean required an unrealistic
        # prompt_tokens-8 threshold. A true next turn necessarily has a
        # nontrivial appended tail. Validate the engine's source and retained
        # prefix directly from the immutable timing record instead.
        live_reuse = bool(t.get("prefix_reuse_source") == "live_state"
                          and (t.get("reused_prompt_tokens") or 0) > 0)
        record["decode"] = {"valid_reuse": live_reuse,
                            "prefix_reuse_source": t.get("prefix_reuse_source"),
                            "prompt_tokens": t.get("prompt_tokens"),
                            "reused_prompt_tokens": t.get("reused_prompt_tokens"),
                            "decode_tokens_per_sec": t.get("decode_tokens_per_sec"),
                            "attention_ms_per_token": 1000*t["decode_attention_s"]/n if n else None,
                            "moe_ms_per_token": 1000*t["decode_moe_s"]/n if n else None,
                            "deltanet_ms_per_token": 1000*t["decode_deltanet_s"]/n if n else None}
        if record["decode"]["valid_reuse"]:
            out["valid_decode_arms"].append(arm)
    out["arms"][arm] = record
out["verdict"] = (
    "descriptive only: one cooled arm per topology is insufficient for an adoption decision; "
    "reverse-order replication is required before changing the canonical OMP setting"
)
(here / os.environ.get("C30_SUMMARY", "phaseC30_worker_topology_summary.json")).write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
