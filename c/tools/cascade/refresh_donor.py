"""Read-only donor source index; never replace immutable donor registry values."""
import hashlib
import json
from pathlib import Path
import subprocess
from run_regression import OUT


def main():
    donor = OUT.parents[3] / "colibri-dory"
    docs = donor / "docs/experiments/dory-native"
    target = OUT / "donor-refresh.json"
    assert not target.exists()
    names = ["DORY_OPTIMISATION.pdl.json", "SEQUENTIAL_DOE.md", "CAUSAL_MODEL.md",
             "OPTIMIZATION_LEDGER.md", "COORDINATION.md", "ROADMAP.md",
             "LANDSCAPE.md", "TRANSFER_REGISTRY.json", "CALR_ROUTE.md", "WORKLOAD_MANIFEST.json"]
    inventory = []
    for name in names:
        raw = (docs / name).read_bytes()
        inventory.append({"path": "docs/experiments/dory-native/" + name, "bytes": len(raw),
                          "sha256": hashlib.sha256(raw).hexdigest()})
    registry = json.loads((docs / "TRANSFER_REGISTRY.json").read_text())
    result = {
        "id": "CASCADE-DONOR-REFRESH-002",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=donor).decode().strip(),
        "scope": "Read-only source/queue refresh; working-file content hashes are authoritative, not assumed equal to commit",
        "inventory": inventory,
        "mechanism_index": [{k: m.get(k) for k in ("id", "name", "status")} for m in registry["mechanisms"]],
        "no_duplicate_registry": "This is only a donor version/index receipt; original donor snapshot values in TRANSFER_REGISTRY.json remain structurally immutable. No new target performance result is inferred.",
        "decision": {
            "M03": "Continue configured regression and retain default-off; existing measured target scope unchanged.",
            "M01_M02": "Unresolved exact float-route eligibility and backend source identity; do not change activation precision to force applicability.",
            "M04": "Qwen already has arena; no incremental saving assigned.",
            "M05_M08": "Recipient arithmetic/tree eligibility unproven; no direct kernel transplant.",
            "M09": "Donor G2 rejection preserved; do not reopen without distinct mechanism.",
            "M13_M18": "Newer diagnostics/lifecycle/tokenizer candidates are source-only, held or control-unqualified in donor; no inferred transferable gain."
        },
        "next_rank": [
            {"rank": 1, "action": "Resolve cheap configured regression gaps for already-large M03 gain", "value": "Protect retention; no new tuning claim"},
            {"rank": 2, "action": "Held-out same-sampler model/regime eligibility and mandatory fixture availability", "value": "Expand proof only if cheap compatible fixtures exist"},
            {"rank": 3, "action": "M01/M02 actual unchanged-precision route inventory", "value": "No GPU test until affected fraction and backend source are resolved"}
        ],
        "Dory_modified": False, "GPU_jobs": 0, "gain": None, "convergence": False
    }
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"donor_commit": result["source_commit"],
                      "mechanisms_indexed": len(result["mechanism_index"]),
                      "documents_hashed": len(inventory)}))


if __name__ == "__main__":
    main()
