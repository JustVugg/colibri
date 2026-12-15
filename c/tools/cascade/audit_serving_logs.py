"""Audit preserved private native stderr without publishing raw machine paths."""
import hashlib
import json
from pathlib import Path
import re
from run_serving import OUT, atomic


def main():
    build = json.loads((OUT / "serving-build.json").read_text())
    private = Path(build["private_directory"])
    audit = {"scope": "Recorded native request stderr snapshots; not a physical GPU-exclusion proof",
             "runs": [], "passed": True}
    for phase in ("diagnostic", "screen"):
        receipt = json.loads((OUT / f"serving-{phase}.json").read_text())
        for run in receipt["runs"]:
            text = (private / run["private_native_log_basename"]).read_text(encoding="utf-8")
            text = text[:-1] if text.endswith("\n") else text
            match = hashlib.sha256(text.encode()).hexdigest() == run["private_native_log_sha256"]
            activated = bool(re.search(r"\[chain\] qwen36: 32 layers on CUDA device", text))
            problems = [line for line in text.splitlines() if re.search(
                r"chain stays off|per-matrix path|device was lost|rebuilding.*CPU|CUDA error|-- stopping",
                line, re.I)]
            good = match and activated and not problems
            audit["runs"].append({"phase": phase, "block": run["block"], "repeat": run["repeat"],
                                  "radix": run["radix"], "log_hash_matches": match,
                                  "full_chain_activated": activated,
                                  "fallback_error_matches": len(problems), "passed": good})
            audit["passed"] &= good
    atomic(OUT / "serving-runtime-audit.json", audit)
    print(json.dumps(audit, indent=2))
    if not audit["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
