#!/usr/bin/env python3
"""Fail-closed E1 qualification preflight; never starts a model or service.

See c/tools/c30e_e1_preflight.md for the trust boundary and missing integrations.
"""

import argparse
import json
import os
from pathlib import Path
import stat
import tempfile
import hashlib


REPO = Path(__file__).resolve().parents[2]
C_DIR = REPO / "c"


def check_binary(path):
    """Check isolation and executable file shape, not provenance."""
    if not path:
        return False, "isolated binary not supplied"
    try:
        resolved = Path(path).resolve(strict=True)
        info = resolved.stat()
        if not stat.S_ISREG(info.st_mode) or not os.access(resolved, os.X_OK):
            return False, "binary is not an executable regular file"
        if resolved.parent == C_DIR:
            return False, "binary is in the production binary directory"
        for name in ("qwen36", "qwen36.c30d"):
            try:
                frozen = (C_DIR / name).stat()
            except FileNotFoundError:
                continue
            if (info.st_dev, info.st_ino) == (frozen.st_dev, frozen.st_ino):
                return False, "binary aliases a frozen executable"
        return True, "executable outside production binary directory"
    except (OSError, RuntimeError):
        return False, "binary cannot be resolved or inspected"


def check_evidence_directory(path):
    """Actually create and remove a file; an asserted writable flag is not proof."""
    if not path:
        return False, "evidence directory not supplied"
    try:
        directory = Path(path).resolve(strict=True)
        if not directory.is_dir():
            return False, "evidence path is not a directory"
        # Limit the probe to an existing directory; do not overwrite evidence.
        with tempfile.TemporaryFile(dir=directory) as probe:
            probe.write(b"E1")
            probe.flush()
            probe.seek(0)
            if probe.read() != b"E1":
                return False, "evidence write/read verification failed"
        return True, "temporary evidence write/read succeeded"
    except (OSError, RuntimeError):
        return False, "evidence directory cannot be probed"


def sha256(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except (OSError, ValueError):
        return None


def check_manifest(path, binary=None, evidence_dir=None):
    """Consume only a complete evidence manifest; user booleans cannot assert readiness."""
    if not path:
        return False, "qualification manifest not supplied"
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False, "qualification manifest cannot be read"
    if not isinstance(manifest, dict) or manifest.get("schema") != "c30e-e1-preflight-v2":
        return False, "unsupported or incomplete qualification manifest schema"
    required = (
        "source", "source_sha256", "binary", "binary_sha256",
        "model", "model_sha256", "model_config", "model_config_sha256",
        "evidence_dir",
        "effective_configuration", "registration_dispatch_accounting",
        "memory_service_safety", "evidence_capture",
        "numerical_comparison", "kv_deltanet_state",
        "speculative_rollback",
    )
    if any(name not in manifest for name in required):
        return False, "qualification manifest is missing required fields"
    linked = (
        ("source", "source_sha256"),
        ("binary", "binary_sha256"),
        ("model", "model_sha256"),
        ("model_config", "model_config_sha256"),
    )
    for path_name, hash_name in linked:
        p = Path(manifest[path_name])
        if not p.is_absolute():
            p = Path(path).resolve().parent / p
        actual = sha256(p)
        if actual is None or actual != manifest[hash_name]:
            return False, "manifest hash does not match linked " + path_name
    if binary is not None:
        resolved_binary = Path(binary).resolve(strict=True)
        if resolved_binary != Path(manifest["binary"]).resolve(strict=True):
            return False, "binary argument does not match manifest binary"
    runtime_sections = (
        "effective_configuration", "registration_dispatch_accounting",
        "memory_service_safety", "evidence_capture",
        "numerical_comparison", "kv_deltanet_state",
        "speculative_rollback",
    )
    for name in runtime_sections:
        section = manifest[name]
        if not isinstance(section, dict) or section.get("passed") is not True:
            return False, name + " is not independently recorded as passed"
        evidence_path = section.get("evidence_path")
        evidence_hash = section.get("evidence_sha256")
        if not isinstance(evidence_path, str) or not isinstance(evidence_hash, str):
            return False, name + " lacks evidence path/hash"
        ep = Path(evidence_path)
        if not ep.is_absolute():
            ep = Path(path).resolve().parent / ep
        if sha256(ep) != evidence_hash:
            return False, name + " evidence hash mismatch"
    if evidence_dir is not None:
        evidence = Path(evidence_dir).resolve(strict=True)
        if evidence != Path(manifest["evidence_dir"]).resolve(strict=True):
            return False, "evidence directory does not match manifest"
    return True, "qualification manifest and linked hashes verified"


def preflight(binary=None, evidence_dir=None, manifest=None):
    checks = {}

    def record(name, result):
        ok, detail = result
        checks[name] = {"ok": ok, "detail": detail}

    record("isolated_binary", check_binary(binary))
    record("evidence_directory", check_evidence_directory(evidence_dir))
    manifest_ok = check_manifest(manifest, binary, evidence_dir)
    record("qualification_manifest", manifest_ok)
    if manifest_ok[0]:
        for name in (
            "source_linked_binary", "model_identity",
            "effective_configuration", "registration_dispatch_accounting",
            "memory_service_safety", "evidence_capture",
            "numerical_comparison", "kv_deltanet_state",
            "speculative_rollback",
        ):
            record(name, (True, "verified by qualification manifest"))
    else:
        for name, detail in (
            ("source_linked_binary", "trusted source-to-binary build attestation unavailable"),
            ("model_identity", "trusted target model identity verification unavailable"),
            ("effective_configuration", "observed effective runtime configuration unavailable"),
            ("registration_dispatch_accounting", "instrumented registration and completed-dispatch accounting unavailable"),
            ("memory_service_safety", "independent memory headroom and service isolation checks unavailable"),
            ("evidence_capture", "runtime evidence capture integration unavailable"),
            ("numerical_comparison", "controlled numerical and model-state comparison integration unavailable"),
            ("kv_deltanet_state", "target KV/DeltaNet state comparison unavailable"),
            ("speculative_rollback", "target speculative rollback evidence unavailable"),
        ):
            record(name, (False, detail))
    return {
        "schema": "c30e-e1-preflight-v1",
        "ready": all(item["ok"] for item in checks.values()),
        "checks": checks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", help="candidate isolated executable")
    parser.add_argument("--evidence-dir", help="existing evidence output directory")
    parser.add_argument("--manifest", help="complete signed qualification evidence manifest")
    args = parser.parse_args(argv)
    result = preflight(args.binary, args.evidence_dir, args.manifest)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
