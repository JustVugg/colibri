#!/usr/bin/env python3
"""Generate distinct model-free specs for campaign abort/ownership controls."""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "c/tools"))
from c30e_e1_observation_profile import CPU, FIXED, INFRA

ROOT = Path("/Users/creemac/colibri/c30e-e1-evidence/campaign-controls-20261208-v1")
ROOT.mkdir(exist_ok=True)
FIXTURE = Path("/Users/creemac/colibri/c30e-e1-evidence/safety/qual-capture-fixture-20261208-v1/evidence/fixture")
SNAP = Path("/Users/creemac/colibri/c30e-e1-evidence/runner-qualification-20261208-v2/control-snapshot.txt")
SHAPE = dict(end=2, layers=2, attention_layers=[1], routed_layers=[0, 1],
             rows=2, logit_rows=1, topk=2, kv_heads=1, head_dim=2,
             kv_bytes=2, rec_cells=2, conv_cells=2, vocab=3, experts=4)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


env = dict(INFRA)
env.update(FIXED)
env.update(CPU)
env["SNAP"] = str(SNAP)
profile = {
    "arm": "cpu", "env": env, "binary": str(FIXTURE), "binary_sha256": sha(FIXTURE),
    "build_features": {"metal": False, "cuda": False, "vulkan": False,
                       "segment_adapter": False, "edge_adapter": False, "qpack": False},
    "retained_capabilities": ["D1_registration_leases", "D2_batched_iq2",
                              "D3_gathered_multi", "D4_matrix_guards_fallback",
                              "shared_admission_retirement", "shared_metadata_telemetry",
                              "cpu_kv_and_state"],
    "model_format": "gguf_text_iq2_gate_up_cpu_down",
    "snapshot": str(SNAP), "snapshot_sha256": sha(SNAP),
    "qpack_dispatch_prohibited": True,
}
names = {
    "r1": str(FIXTURE),
    "r2": str(FIXTURE),
    "fail": "/usr/bin/false",
    "after-abort": str(FIXTURE),
}
for name, binary in names.items():
    p = dict(profile)
    if binary != str(FIXTURE):
        p["binary"] = binary
        p["binary_sha256"] = sha(binary)
    obj = {"run_id": f"campaign-control-{name}-20261208-v1", "threads": "1",
           "campaign_id": "campaign-controls-20261208-v1", "profile": p,
           "capture": {"path": str(ROOT / f"capture-{name}.bin"), "spec": SHAPE},
           "argv": [binary]}
    (ROOT / f"spec-{name}.json").write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
print(json.dumps({"root": str(ROOT), "specs": sorted(names)}, indent=2))
