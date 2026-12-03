#!/usr/bin/env python3
"""Read-only target tensor inventory. This is not an E1 runtime qualification."""

import argparse
import json
import sys
from collections import Counter

from gguf_reader import GGUFReader, GGUFError


def inventory(path):
    with GGUFReader(path) as gg:
        layers = []
        for layer in range(40):
            matrices = {}
            for part in ("gate", "up", "down"):
                t = gg.tensor(f"blk.{layer}.ffn_{part}_exps.weight")
                expected = [512, 2048, 256] if part == "down" else [2048, 512, 256]
                if t["dims"] != expected:
                    raise ValueError(f"layer {layer} {part}: unexpected dimensions {t['dims']}")
                matrices[part] = t["type_name"]
            layers.append({"layer": layer, **matrices,
                           "iq2_pair_candidate": matrices["gate"] == "IQ2_XXS"
                           and matrices["up"] == "IQ2_XXS"})
        return {
            "kind": "static_tensor_inventory",
            "runtime_qualification": False,
            "model_identity_verified": False,
            "registration_verified": False,
            "dispatch_verified": False,
            "tensor_count": len(gg.tensors),
            "candidate_layers": sum(row["iq2_pair_candidate"] for row in layers),
            "formats": {part: dict(sorted(Counter(row[part] for row in layers).items()))
                        for part in ("gate", "up", "down")},
            "layers": layers,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="target GGUF file (read-only)")
    args = parser.parse_args()
    try:
        result = inventory(args.model)
    except (OSError, GGUFError, ValueError) as exc:
        print(f"inventory refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
