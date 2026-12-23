"""Read-only post-run artifact inventory; availability is not passed coverage."""
import hashlib
import json
from pathlib import Path
from run_regression import OUT


def main():
    target = OUT / "full-regression-cache-inventory.json"
    assert not target.exists()
    run = json.loads((OUT / "full-regression-results.json").read_text())
    c = Path(run["private_directory"]) / "c"
    rows = []
    for name in run["C_inventory"]:
        binary = c / name
        dep = binary.with_suffix(".d")
        row = {"binary": name, "available": binary.is_file(),
               "depfile_available": dep.is_file(), "passed_credit": False}
        if binary.is_file():
            raw = binary.read_bytes()
            row.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                       MZ_signature=raw.startswith(b"MZ"))
        if dep.is_file():
            row["depfile_sha256"] = hashlib.sha256(dep.read_bytes()).hexdigest()
        rows.append(row)
    receipt = {
        "experiment": run["experiment"], "source_commit": run["source_commit"],
        "scope": "Read-only inventory after all C-build/Python stages; does not reconstruct availability at timeout",
        "configured_entries": len(rows), "available_entries": sum(r["available"] for r in rows),
        "available_with_depfile": sum(r["available"] and r["depfile_available"] for r in rows),
        "missing": [r["binary"] for r in rows if not r["available"]],
        "artifacts": rows,
        "reuse_gate": "Any later continuation must freeze a separate bounded plan, verify source/build/dependency identity and binary completeness before execution; no rebuild/test retry launched here",
        "G5": "HOLD; no available binary is credited as executed/passed",
        "GPU_jobs": 0, "native_test_processes_started": 0
    }
    target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in
                      ("configured_entries", "available_entries", "available_with_depfile", "missing", "G5")}, indent=2))


if __name__ == "__main__":
    main()
