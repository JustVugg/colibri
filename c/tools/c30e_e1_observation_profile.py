#!/usr/bin/env python3
"""Non-executing C30e E1 Qwen IQ2 profile gate; NOT qualification authority.

Never starts an engine or opens model weights. A later separately authorized
runner must bind the binary/snapshot identities, effective registration and
dispatch events, monitored cleanup and independently checked evidence.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

FIXED = {
    "PPL": "1", "OMP_NUM_THREADS": "1", "Q36_KV": "f16",
    "COLI_LOOKUP": "0", "Q36_MTP": "0", "Q36_EXP_I8": "0",
    "COLI_METAL_IQ2_FUSE_GU": "0", "COLI_PROMPT_CACHE": "0",
    "Q36_E1_ACCOUNTING": "1", "Q36_IQ2_VERBOSE": "1",
    "COLI_METAL_RESSET": "0", "COLI_METAL_UNTRACKED": "0",
}
METAL = {
    "COLI_METAL_IQ2_XXS": "1", "COLI_METAL_IQ2_ZC_REG": "1",
    "Q36_GQ_ZC": "1", "COLI_METAL_IQ2_XXS_BATCH": "1",
}
CPU = {
    "COLI_METAL_IQ2_XXS": "0", "COLI_METAL_IQ2_ZC_REG": "0",
    "Q36_GQ_ZC": "0", "COLI_METAL_IQ2_XXS_BATCH": "0",
}
# No inherited environment is permitted. The loader/OS keys below are fixed
# infrastructure only; never accept arbitrary DYLD, qpack, tier, diagnostic,
# force, routing, precision, ring, cache, or speculative overrides.
INFRA = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": "/nonexistent"}
REQUIRED_FEATURES = {
    "metal": True, "cuda": False, "vulkan": False, "segment_adapter": False,
    "edge_adapter": False,
}
REQUIRED_CAPABILITIES = {
    "D1_registration_leases", "D2_batched_iq2", "D3_gathered_multi",
    "D4_matrix_guards_fallback", "shared_admission_retirement",
    "shared_metadata_telemetry", "cpu_kv_and_state",
}
PROHIBITED_DISPATCH = {
    "qpack_affine", "slot_affine", "fused_layer_gu", "gpu_kv_write",
    "gpu_kv_clear", "gpu_down", "fused_glm", "generic_moe", "async_moe",
    "spinner", "residency_set", "untracked_hazard", "cuda", "vulkan",
    "diagnostic_force", "verify_draft",
}
REQUIRED_DISPATCH = {"iq2_gemv", "iq2_gathered_multi", "cpu_kv"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check(spec):
    if not isinstance(spec, dict):
        return ["profile must be an object"]
    errors = []
    arm = spec.get("arm")
    if arm not in ("cpu", "metal"):
        return ["arm must be cpu or metal"]
    expected = INFRA | FIXED | (METAL if arm == "metal" else CPU)
    expected["SNAP"] = spec.get("snapshot", "")
    if not isinstance(expected["SNAP"], str) or not expected["SNAP"] or \
       not Path(expected["SNAP"]).is_absolute():
        errors.append("snapshot absolute path missing")
    elif Path(expected["SNAP"]).resolve().is_relative_to(REPO):
        errors.append("snapshot must be outside the checkout")
    env = spec.get("env")
    if env != expected:
        extras = set(env) - set(expected) if isinstance(env, dict) else set()
        errors.append("environment differs from exact allowlist" +
                      (f": extra {sorted(extras)}" if extras else ""))
    binary = spec.get("binary", "")
    digest = spec.get("binary_sha256", "")
    if not isinstance(binary, str) or not binary or not Path(binary).is_file() or \
       not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or \
       sha256(binary) != digest:
        errors.append("binary identity mismatch")
    elif Path(binary).resolve().is_relative_to(REPO):
        errors.append("frozen binary must be outside the checkout")
    features = spec.get("build_features", {})
    if not isinstance(features, dict):
        features = {}
    required_features = REQUIRED_FEATURES | {"metal": arm == "metal"}
    for name, required in required_features.items():
        if features.get(name) is not required:
            errors.append(f"build feature {name} is not {required}")
    if features.get("qpack") is not False and features.get("qpack") is not True:
        errors.append("qpack linkage unknown")
    if features.get("qpack") and not spec.get("qpack_dispatch_prohibited"):
        errors.append("linked qpack needs a bound zero-dispatch contract")
    capabilities = spec.get("retained_capabilities", [])
    if not isinstance(capabilities, list) or \
       not REQUIRED_CAPABILITIES.issubset(set(x for x in capabilities if isinstance(x, str))):
        errors.append("D1-D4 or shared infrastructure capability omitted")
    if spec.get("model_format") != "gguf_text_iq2_gate_up_cpu_down":
        errors.append("target layout/format not bound")
    snap_digest = spec.get("snapshot_sha256")
    if not isinstance(snap_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", snap_digest):
        errors.append("snapshot digest missing (not read here)")
    return errors


def check_effective(spec, events):
    """Bound synthetic/observed routing claims; cannot authenticate events."""
    errors = check(spec)
    if not isinstance(events, dict) or not events.get("bound_to_binary_and_snapshot"):
        return errors + ["runtime event identity missing"]
    dispatches = events.get("dispatches", [])
    if not isinstance(dispatches, list):
        return errors + ["dispatch list missing"]
    paths = set(x for x in dispatches if isinstance(x, str))
    if len(paths) != len(dispatches):
        errors.append("duplicate or malformed dispatch entries")
    if paths & PROHIBITED_DISPATCH:
        errors.append(f"forbidden dispatch: {sorted(paths & PROHIBITED_DISPATCH)}")
    if isinstance(spec, dict) and spec.get("arm") == "metal":
        if events.get("registration") != "mapped_active":
            errors.append("mapped Metal registration not demonstrated")
        if not REQUIRED_DISPATCH.issubset(paths):
            errors.append("positive D2/D3 and CPU KV routing not demonstrated")
        consumed = events.get("completed_published_consumed_iq2")
        if not isinstance(consumed, int) or consumed < 1:
            errors.append("no consumed Metal IQ2 observation")
    elif "iq2_gemv" in paths or "iq2_gathered_multi" in paths:
        errors.append("CPU reference dispatched Metal IQ2")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", required=True)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    errors = check(spec)
    print(json.dumps({"profile_admissible": not errors, "errors": errors,
                      "engine_started": False, "qualification": False},
                     sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
