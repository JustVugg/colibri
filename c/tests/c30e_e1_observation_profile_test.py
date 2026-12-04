#!/usr/bin/env python3
"""Pure synthetic profile refusal matrix; never opens a model or an engine."""
import copy
import hashlib
import importlib.util
import tempfile
from pathlib import Path


MODULE = Path(__file__).resolve().parents[1] / "tools/c30e_e1_observation_profile.py"
spec_module = importlib.util.spec_from_file_location("profile", MODULE)
profile = importlib.util.module_from_spec(spec_module)
spec_module.loader.exec_module(profile)


def main():
    with tempfile.TemporaryDirectory(prefix="c30e-profile-") as temp:
        binary = Path(temp) / "synthetic-binary"
        binary.write_bytes(b"not a Qwen engine")
        spec = {
            "arm": "metal", "binary": str(binary),
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "snapshot": "/outside/repo/frozen-snapshot",
            "snapshot_sha256": "a" * 64, "model_format": "gguf_text_iq2_gate_up_cpu_down",
            "env": profile.INFRA | profile.FIXED | profile.METAL |
                   {"SNAP": "/outside/repo/frozen-snapshot"},
            "build_features": profile.REQUIRED_FEATURES | {"qpack": True},
            "qpack_dispatch_prohibited": True,
            "retained_capabilities": sorted(profile.REQUIRED_CAPABILITIES),
        }
        events = {"bound_to_binary_and_snapshot": True,
                  "registration": "mapped_active",
                  "dispatches": sorted(profile.REQUIRED_DISPATCH),
                  "completed_published_consumed_iq2": 1}
        assert not profile.check(spec)
        assert not profile.check_effective(spec, events)
        failures = {
            "qpack override": ("env", "QWEN36_QPACK", "other-container"),
            "cuda tier": ("build_features", "cuda", True),
            "vulkan tier": ("build_features", "vulkan", True),
            "fused GU": ("env", "COLI_METAL_IQ2_FUSE_GU", "1"),
            "residency": ("env", "COLI_METAL_RESSET", "1"),
            "untracked": ("env", "COLI_METAL_UNTRACKED", "1"),
            "alternate int8": ("env", "Q36_EXP_I8", "1"),
            "diagnostic force": ("env", "C30E_VERIFY_AT", "1"),
            "normal verify": ("env", "COLI_LOOKUP", "1"),
            "CPU KV override": ("env", "Q36_KV", "f32"),
            "missing D3": ("retained_capabilities", None, []),
            "different binary": ("binary_sha256", None, "0" * 64),
        }
        for name, (parent, key, value) in failures.items():
            altered = copy.deepcopy(spec)
            if key is None:
                altered[parent] = value
            else:
                altered[parent][key] = value
            assert profile.check(altered), name
        assert profile.check({"arm": "metal", "snapshot": 123, "env": None})
        assert profile.check([])
        for name, change in {
            "qpack dispatch": {"dispatches": ["qpack_affine"]},
            "GPU KV": {"dispatches": ["gpu_kv_write"]},
            "missing mapping": {"registration": "copied"},
            "missing IQ2": {"dispatches": ["cpu_kv"]},
            "no consumption": {"completed_published_consumed_iq2": 0},
            "unbound events": {"bound_to_binary_and_snapshot": False},
        }.items():
            altered = events | change
            assert profile.check_effective(spec, altered), name
        cpu = copy.deepcopy(spec)
        cpu["arm"] = "cpu"
        cpu["env"] = profile.INFRA | profile.FIXED | profile.CPU | {"SNAP": spec["snapshot"]}
        cpu["build_features"]["metal"] = False
        assert not profile.check(cpu)
        assert profile.check_effective(cpu, {"bound_to_binary_and_snapshot": True,
                                              "dispatches": ["cpu_kv"]}) == []
        assert profile.check_effective(cpu, events)  # GPU dispatch in CPU arm
        print("PROFILE 12 launch/build and 6 effective negative controls PASS; engine_started=no")


if __name__ == "__main__":
    main()
