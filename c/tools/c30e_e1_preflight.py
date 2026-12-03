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


def preflight(binary=None, evidence_dir=None):
    checks = {}

    def record(name, result):
        ok, detail = result
        checks[name] = {"ok": ok, "detail": detail}

    record("isolated_binary", check_binary(binary))
    record("evidence_directory", check_evidence_directory(evidence_dir))
    # These are deliberately not populated from a user-provided JSON file,
    # environment variable, CLI boolean, log, or unverifiable build manifest.
    for name, detail in (
        ("source_linked_binary", "trusted source-to-binary build attestation unavailable"),
        ("model_identity", "trusted target model identity verification unavailable"),
        ("effective_configuration", "observed effective runtime configuration unavailable"),
        ("registration_dispatch_accounting", "instrumented registration and completed-dispatch accounting unavailable"),
        ("memory_service_safety", "independent memory headroom and service isolation checks unavailable"),
        ("evidence_capture", "runtime evidence capture integration unavailable"),
        ("numerical_comparison", "controlled numerical and model-state comparison integration unavailable"),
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
    args = parser.parse_args(argv)
    result = preflight(args.binary, args.evidence_dir)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
