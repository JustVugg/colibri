"""Freeze retained source identity and a minimal radix x prefix G4 design."""
import hashlib
import json
from run_screen import ROOT, generate_header

OUT = ROOT / "docs/experiments/cascade"


def normalize_header(text):
    # Only newline transport and placement of these two standard includes differ.
    return text.replace("\r\n", "\n").replace("#include <float.h>\n", "").replace("#include <limits.h>\n", "")


def main():
    path = OUT / "retained-plan.json"
    if path.exists():
        raise RuntimeError("Retained plan already frozen; preserve it")
    _, _, prototype = generate_header()
    retained = (ROOT / "c/qwen36_sample.h").read_text()
    assert normalize_header(retained) == normalize_header(prototype), "retained source differs from measured prototype"
    old = json.loads((OUT / "heldout-plan.json").read_text())
    plan = {
        "id": "CASCADE-Q36-G4-001", "version": 1,
        "approval": "CASCADE-AUTH-20261129-001", "owner": "Cascade branch; parent integrates shared code via reviewed PR",
        "source_identity": {
            "header": "c/qwen36_sample.h",
            "normalized_header_sha256": hashlib.sha256(normalize_header(retained).encode()).hexdigest(),
            "prototype_equivalent": True,
            "normalization": "LF newlines; remove only float.h and limits.h include lines for include-placement equivalence",
            "prototype_reference": "serving-build.json / sample-screen.json; no profiling wrapper retained"},
        "build": {"same_host_flags_as": "serving-build.json", "instrumentation": "none in retained host",
                  "backend": "same pinned retained reference CUDA DLL/runtime; binary source revision still unknown",
                  "fresh_source_snapshot": True, "installed_overwrite": False},
        "cpu_gates": ["actual retained header independent 1612-draw oracle, selector unset/1/other",
                      "self-contained complete rank/fallback/DAZ/OOM/TLS/RNG-state oracle in c/tests/test_qwen36_sample_radix.c",
                      "source equivalence, environment registry and docs"],
        "environment": dict(old["environment"], COLI_PREFIX_LOG="1", COLI_ENV_DUMP="1", COLI_ENV_STRICT="1"),
        "prompt": {"source": "heldout-prompts.json", "key": "heldout_mid",
                   "native_tokens": 263, "max_generated": 32, "seed": 73,
                   "temperature": .7, "top_p": 1.},
        "factors": {"radix": [0, 1], "prefix_reuse": [0, 1]},
        "cells": [{"prefix": 0, "radix": 0}, {"prefix": 0, "radix": 1},
                  {"prefix": 1, "radix": 1}, {"prefix": 1, "radix": 0}],
        "rank": "full four-corner 2x2, no aliased interaction; one bounded process per cell, not a confidence interval",
        "requests": ["same original short greedy warmup,8 tokens", "263-token greedy control,32 tokens",
                     "same263-token full-sort sampled continuation,32 tokens; repeats prompt to exercise reuse"],
        "prediction": {"correctness": "retained unset/explicit0/1 and prototype produce same emitted hashes/counts/stops at matching seed/input",
                       "prefix": "prefix1 sampled request reaches snapshot/reuse; prefix0 reaches none",
                       "interaction": "prefix work elimination changes latency fraction, not sorting/RNG semantics; do not add isolated speedups"},
        "gates": {"stop": "Any identity, source, correctness, route, capacity, fallback or reuse-attribution mismatch is HOLD, no retry",
                  "G4_scope": "retained shared sampler plus actual native CUDA/prefix path only",
                  "G5": "not credited by these CPU/four-cell gates; configured suite/API/tools/cancel/rollback still required"},
        "budget": {"maximum_model_starts": 4, "maximum_total_wall_s": 600, "maximum_process_wall_s": 180,
                   "concurrency": 1, "automatic_retry": False},
        "rollback": "Leave selector absent/0 for original qsort; revert isolated shared-source commit if review rejects; installed reference untouched"}
    path.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({"id": plan["id"], "source_identity": plan["source_identity"],
                      "cells": plan["cells"], "budget": plan["budget"]}, indent=2))


if __name__ == "__main__":
    main()
