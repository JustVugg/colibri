#!/usr/bin/env python3
"""Generate the finite, pre-registered ordinary target arm specs (no launch)."""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path("/Users/creemac/colibri/colibri")
sys.path.insert(0, str(REPO / "c/tools"))
from c30e_e1_observation_profile import CPU, FIXED, INFRA, METAL
from c30e_e1_qual_capture import expected_size
from c30e_e1_execution import PINNED_BINARIES

ROOT = Path("/Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v4")
SPECS = ROOT / "specs"
CAPS = ROOT / "captures"
SPECS.mkdir(parents=True, exist_ok=True)
CAPS.mkdir(parents=True, exist_ok=True)

SNAP = Path("/Users/creemac/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri")
SNAP_SHA = "8f9589d91d7b4f41f912d758436205b537055227a8c4ff38b8a2ee8c06774d18"
PREFIX = Path("/Users/creemac/colibri/c30e-e1-evidence/first-divergence/prefix36.json")
PREFIX_SHA = "6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d"
BUILD = Path("/Users/creemac/colibri/c30e-e1-evidence/gated-diagnostic-binding-20261208-v2")
FEATURES = {"metal": None, "cuda": False, "vulkan": False, "segment_adapter": False,
            "edge_adapter": False, "qpack": False}
CAPABILITIES = ["D1_registration_leases", "D2_batched_iq2", "D3_gathered_multi",
                "D4_matrix_guards_fallback", "shared_admission_retirement",
                "shared_metadata_telemetry", "cpu_kv_and_state"]
SHAPE_BASE = dict(layers=40,
                  attention_layers=[3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
                  # Layer 39 routes IQ2_S on CPU; the writer records it as well.
                  routed_layers=list(range(40)), kv_heads=2, head_dim=256,
                  kv_bytes=2, rec_cells=524288, conv_cells=24576,
                  vocab=248320, experts=256, topk=8, logit_rows=1)
CHECKPOINTS = {"prefill08": dict(end=8, rows=8),
               "decode09": dict(end=9, rows=1),
               "decode37": dict(end=37, rows=1)}
assert hashlib.sha256(PREFIX.read_bytes()).hexdigest() == PREFIX_SHA
last_reachable_end = len(json.loads(PREFIX.read_text())["full_ids"]) - 1
# Second-repeat compare is wired by arm/checkpoint to the first-repeat capture.
index = {}
for arm in ("cpu", "metal"):
    binary, bsha = BUILD / f"qwen36-gated-{arm}", PINNED_BINARIES[arm]
    env = dict(INFRA)
    env.update(FIXED)
    env.update(METAL if arm == "metal" else CPU)
    env["SNAP"] = str(SNAP)
    profile = {
        "arm": arm, "env": env, "binary": str(binary), "binary_sha256": bsha,
        "build_features": dict(FEATURES, metal=(arm == "metal"), qpack=(arm == "metal")),
        "retained_capabilities": CAPABILITIES,
        "model_format": "gguf_text_iq2_gate_up_cpu_down",
        "snapshot": str(SNAP), "snapshot_sha256": SNAP_SHA,
        "qpack_dispatch_prohibited": True,
    }
    for cp, fields in CHECKPOINTS.items():
        shape = dict(SHAPE_BASE, **fields)
        count, size = expected_size(shape)
        for rep in (1, 2):
            cap = CAPS / f"{arm}-{cp}-r{rep}.bin"
            obj = {
                "run_id": f"ordinary-{arm}-{cp}-r{rep}-20261208-v4",
                "threads": "1",
                "campaign_id": "ordinary-initial-20261208-v4",
                "campaign_dir": str((ROOT / "campaign").resolve()),
                "profile": profile,
                "capture": {"path": str(cap), "spec": shape},
                "argv": [str(binary), "16", "4", str(PREFIX)],
                "prefix_sha256": PREFIX_SHA,
            }
            if rep == 2:
                obj["compare"] = str(CAPS / f"{arm}-{cp}-r1.bin")
            path = SPECS / f"{arm}-{cp}-r{rep}.json"
            path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
            index[path.name] = {"arm": arm, "checkpoint": cp, "repeat": rep,
                                "end": shape["end"], "rows": shape["rows"],
                                "records": count, "bytes": size,
                                "capture": str(cap), "compare": obj.get("compare"),
                                "checkpoint_reachable": shape["end"] <= last_reachable_end,
                                "qpack_linked": arm == "metal"}
(ROOT / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
print(json.dumps({"specs": len(index), "root": str(ROOT),
                  "unreachable": sum(not entry["checkpoint_reachable"] for entry in index.values()),
                  "launches": 0}, indent=2))
