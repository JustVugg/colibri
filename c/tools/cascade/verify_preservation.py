"""Post-trial read-only original-weight/config/runtime preservation check."""
import argparse
import json
from pathlib import Path
from run_serving import OUT, fingerprint, atomic


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--reference-runtime", type=Path, required=True)
    p.add_argument("--output", type=Path, default=OUT / "serving-preservation.json")
    args = p.parse_args()
    if args.output.exists():
        raise RuntimeError("Refusing to overwrite an earlier preservation receipt")
    inventory = json.loads((OUT / "recipient-inventory.json").read_text())
    build = json.loads((OUT / "serving-build.json").read_text())
    link = json.loads((args.model_dir / "gguf.json").read_text())
    weights = Path(link["gguf"])
    receipts = {name: fingerprint(args.model_dir / name) == record["sha256"]
                for name, record in inventory["local_files"].items()}
    receipts["full_original_weights"] = fingerprint(weights) == inventory["weight_sha256"]
    receipts["original_weights_size"] = weights.stat().st_size == inventory["weight_bytes"]
    for name in ("coli_cuda.dll", "cudart64_12.dll"):
        receipts["installed_reference_" + name] = fingerprint(args.reference_runtime / name) == build["artifacts"][name]["sha256"]
    report = {"scope": "Read-only post-trial hashes against pre-trial inventory/copied reference identities",
              "checks": receipts, "passed": all(receipts.values()),
              "does_not_prove": "No claim about unrelated installed files or task-quality regression coverage"}
    atomic(args.output, report)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
