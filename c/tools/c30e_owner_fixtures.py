#!/usr/bin/env python3
"""Build and run bounded C30e ownership fixtures in a fresh temporary directory.

These focused fixtures are not an ownership qualification or a model run.
Requires macOS, Xcode command-line tools and libomp at /opt/homebrew/opt/libomp.
Timeouts apply to the direct child, not necessarily its descendants.
"""
import os
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

C = Path(__file__).resolve().parents[1]
OMP = Path("/opt/homebrew/opt/libomp")

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def run(args, *, env, timeout):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([str(x) for x in args], cwd=C, env=env, timeout=timeout, check=True)


def main():
    if sys.platform != "darwin" or not (OMP / "include/omp.h").is_file():
        print("unsupported: macOS and /opt/homebrew/opt/libomp required", file=sys.stderr)
        return 1
    # Do not inherit model, placement, or dynamic-loader overrides.
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "OMP_NUM_THREADS": "1",
           "COLI_METAL_IQ2_XXS": "0"}
    with tempfile.TemporaryDirectory(prefix="c30e-owner-") as tmp:
        obj = Path(tmp) / "backend.o"
        run(["clang++", "-std=gnu++17", "-fobjc-arc", "-O1",
             "-Wno-deprecated-declarations", "-DCOLI_METAL_LIFETIME_TEST",
             "-c", "backend_metal.mm", "-o", obj], env=env, timeout=120)
        print(json.dumps({"evidence": "build", "engine_sha256": digest(C / "qwen36.c"),
                          "backend_sha256": digest(C / "backend_metal.mm"),
                          "header_sha256": digest(C / "backend_metal.h"),
                          "backend_object_sha256": digest(obj)}, sort_keys=True), flush=True)
        for name in ("test_qwen36_fallback_owner_observe",
                     "test_qwen36_registered_fallback_owner",
                     "test_qwen36_iq2_dispatch_fallback",
                     "test_qwen36_expert_zc_fallback"):
            exe = Path(tmp) / name
            run(["clang", "-O1", "-Wno-deprecated-declarations", "-DCOLI_METAL",
                 "-DCOLI_METAL_LIFETIME_TEST", "-ffunction-sections",
                 "-fdata-sections", "-Xpreprocessor", "-fopenmp",
                 "-I" + str(OMP / "include"), "tests/" + name + ".c", obj,
                 "-Wl,-dead_strip", "-L" + str(OMP / "lib"), "-lomp",
                 "-framework", "Metal", "-framework", "Foundation",
                 "-framework", "Accelerate", "-lc++", "-o", exe],
                env=env, timeout=120)
            print(json.dumps({"evidence": "fixture", "name": name,
                              "source_sha256": digest(C / "tests" / (name + ".c")),
                              "binary_sha256": digest(exe)}, sort_keys=True), flush=True)
            run([exe], env=env, timeout=30)
            print(json.dumps({"evidence": "fixture_result", "name": name,
                              "exit_code": 0}, sort_keys=True), flush=True)
    print("Focused fixtures completed; E1 ownership remains unqualified.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"fixture runner failed: {exc}", file=sys.stderr)
        sys.exit(1)
