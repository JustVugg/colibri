#!/usr/bin/env python3
"""Create model-free control specs for supervised runner qualification."""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path("/Users/creemac/colibri/colibri")
sys.path.insert(0, str(REPO / "c/tools"))
from c30e_e1_observation_profile import CPU, FIXED, INFRA

ROOT = Path("/Users/creemac/colibri/c30e-e1-evidence/runner-qualification-20261208-v2")
ROOT.mkdir(exist_ok=True)
FIXTURE = Path("/Users/creemac/colibri/c30e-e1-evidence/safety/qual-capture-fixture-20261208-v1/evidence/fixture")
SNAP = ROOT / "control-snapshot.txt"
SNAP.write_text("model-free control snapshot; not a model or weights\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


SHAPE = dict(end=2, layers=2, attention_layers=[1], routed_layers=[0, 1],
             rows=2, logit_rows=1, topk=2, kv_heads=1, head_dim=2,
             kv_bytes=2, rec_cells=2, conv_cells=2, vocab=3, experts=4)
BASE = dict(INFRA)
BASE.update(FIXED)
BASE.update(CPU)
BASE["SNAP"] = str(SNAP)


def spec(run_id, binary, evidence, capture_name, argv):
    return {
        "run_id": run_id,
        "threads": "1",
        "profile": {
            "arm": "cpu",
            "env": BASE,
            "binary": str(binary),
            "binary_sha256": sha(binary),
            "build_features": {"metal": False, "cuda": False, "vulkan": False,
                               "segment_adapter": False, "edge_adapter": False,
                               "qpack": False},
            "retained_capabilities": ["D1_registration_leases", "D2_batched_iq2",
                                      "D3_gathered_multi", "D4_matrix_guards_fallback",
                                      "shared_admission_retirement",
                                      "shared_metadata_telemetry", "cpu_kv_and_state"],
            "model_format": "gguf_text_iq2_gate_up_cpu_down",
            "snapshot": str(SNAP),
            "snapshot_sha256": sha(SNAP),
            "qpack_dispatch_prohibited": True,
        },
        "capture": {"path": str(evidence / capture_name), "spec": SHAPE},
        "argv": argv,
    }


sets = {
    "positive": spec("runner-control-positive-20261208-v1", FIXTURE, ROOT / "positive", "capture.bin", [str(FIXTURE)]),
    "preflight-refusal": {"run_id": "runner-control-preflight-refusal-20261208-v1",
        "threads": "1",
        "profile": spec("runner-control-positive-20261208-v1", FIXTURE, ROOT, "positive-capture.bin", [str(FIXTURE)])["profile"],
        "capture": {"path": str(ROOT / "pre-existing-capture.bin"), "spec": SHAPE},
        "argv": [str(FIXTURE)]},
    "abort": spec("runner-control-abort-20261208-v1", Path("/usr/bin/false"), ROOT / "abort", "capture.bin", ["/usr/bin/false"]),
}
for name, obj in sets.items():
    (ROOT / f"spec-{name}.json").write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
(ROOT / "pre-existing-capture.bin").write_bytes(b"pre-existing destination\n")
print(json.dumps({k: str(ROOT / f"spec-{k}.json") for k in sets}, indent=2))
