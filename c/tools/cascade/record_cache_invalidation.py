"""Index the one read-only Make invalidation diagnostic; do not rerun Make."""
import hashlib
import json
from pathlib import Path
from run_regression import OUT


def main():
    target = OUT / "C-cache-invalidation-diagnostic.json"
    assert not target.exists()
    prior = OUT / "C-cache-preflight.json"
    result = json.loads(prior.read_text())
    log = Path(result["private_directory"]) / "cache-invalidation-diagnostic.log"
    raw = log.read_bytes()
    text = raw.decode("utf-8")
    reasons = [line.strip() for line in text.splitlines()
               if "Prerequisite " in line and "newer than target" in line]
    assert len(reasons) == 2 and ".build-config" in reasons[0]
    receipt = {
        "id": "CASCADE-Q36-C-CACHE-INVALIDATION-001",
        "failed_preflight_sha256": hashlib.sha256(prior.read_bytes()).hexdigest(),
        "source_commit": result["source_commit"],
        "planned_cached_rebuild": result["sealed_entries_planned_for_rebuild"],
        "private_log_basename": log.name, "private_log_sha256": hashlib.sha256(raw).hexdigest(),
        "dry_run_only": True, "native_compilations": 0,
        "Make_explanation": reasons,
        "decision": "Preserve failed admission; allow only the named shared-object/test refresh in a separately frozen v2 plan. Never fake timestamps or blanket-rebuild cache.",
        "old_failure_waived": False, "G5": "HOLD"
    }
    target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
