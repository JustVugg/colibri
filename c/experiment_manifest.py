#!/usr/bin/env python3
"""Validate reproducible, one-variable Colibri experiment records."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _run(record, name):
    run = _object(record.get(name), name)
    config = _object(run.get("config"), f"{name}.config")
    samples = _object(run.get("samples"), f"{name}.samples")
    speeds = samples.get("tok_s")
    if (not isinstance(speeds, list) or len(speeds) < 3 or
            any(not _finite_number(v) or v <= 0 for v in speeds)):
        raise ValueError(f"{name}.samples.tok_s must contain at least 3 positive finite values")
    median = run.get("median_tok_s")
    try:
        matches_median = (_finite_number(median) and
                          math.isclose(median, statistics.median(speeds), rel_tol=1e-6))
    except OverflowError:
        matches_median = False
    if not matches_median:
        raise ValueError(f"{name}.median_tok_s must equal the sample median")
    evidence = _object(run.get("evidence"), f"{name}.evidence")
    _text(evidence.get("uri"), f"{name}.evidence.uri")
    digest = evidence.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError(f"{name}.evidence.sha256 must be 64 hex characters")
    if any(c not in "0123456789abcdefABCDEF" for c in digest):
        raise ValueError(f"{name}.evidence.sha256 must be hexadecimal")
    quality = _object(run.get("quality"), f"{name}.quality")
    _text(quality.get("method"), f"{name}.quality.method")
    if quality.get("passed") is not True:
        raise ValueError(f"{name}.quality.passed must be true")
    return config


def _same_config_value(left, right):
    # JSON booleans are not numbers, even though Python's True == 1. Compare
    # containers recursively so nested flags cannot hide another changed variable.
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same_config_value(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _same_config_value(a, b) for a, b in zip(left, right))
    return left == right


def validate(record):
    """Return a normalized summary or raise ValueError with an exact field."""
    _object(record, "manifest")
    if record.get("version") != 1:
        raise ValueError("version must be 1")
    for field in ("hypothesis", "commit", "model", "command", "prompt_hash"):
        _text(record.get(field), field)
    commit = record["commit"]
    if len(commit) != 40:
        raise ValueError("commit must be a full 40-character git SHA")
    if any(c not in "0123456789abcdefABCDEF" for c in commit):
        raise ValueError("commit must be hexadecimal")
    hardware = _object(record.get("hardware"), "hardware")
    for field in ("cpu", "ram", "storage", "os"):
        _text(hardware.get(field), f"hardware.{field}")
    warmup = record.get("warmup_runs")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup_runs must be a non-negative integer")

    baseline = _run(record, "baseline")
    trial = _run(record, "trial")
    keys = sorted(set(baseline) | set(trial))
    actual = [key for key in keys if key not in baseline or key not in trial or
              not _same_config_value(baseline[key], trial[key])]
    declared = record.get("changed_variables")
    if not isinstance(declared, list) or len(declared) != 1 or not isinstance(declared[0], str):
        raise ValueError("changed_variables must name exactly one variable")
    if actual != declared:
        raise ValueError(f"changed_variables {declared!r} does not match config diff {actual!r}")
    outcome = record.get("outcome")
    if outcome not in ("improvement", "regression", "no-change"):
        raise ValueError("outcome must be improvement, regression, or no-change")
    return {
        "variable": actual[0],
        "baseline_tok_s": record["baseline"]["median_tok_s"],
        "trial_tok_s": record["trial"]["median_tok_s"],
        "outcome": outcome,
    }


def validate_path(path):
    path = Path(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    return validate(record)


def input_digest(bindings):
    """Fingerprint a declared set of local files by logical name and content."""
    files = {}
    for binding in bindings:
        name, sep, path = binding.partition("=")
        if not sep or not name.strip() or name != name.strip() or not path:
            raise ValueError("expected NAME=PATH for each input")
        if name in files:
            raise ValueError(f"duplicate input: {name}")
        files[name] = Path(path)
    required = {"source", "executable", "config", "fixture", "environment"}
    missing = required.difference(files)
    if missing:
        raise ValueError("missing inputs: " + ", ".join(sorted(missing)))

    hashes = {}
    for name, path in files.items():
        if not path.is_file():
            raise ValueError(f"{name} must be a regular file")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    payload = {"schema": "colibri.experiment-inputs/v1", "files": hashes}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-digest", action="store_true",
                        help="hash NAME=PATH inputs instead of validating results")
    parser.add_argument("manifests", nargs="+", help="result manifests or named inputs")
    args = parser.parse_args(argv)
    if args.input_digest:
        try:
            print(input_digest(args.manifests))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return 0
    failed = False
    for name in args.manifests:
        try:
            summary = validate_path(name)
            print(f"{name}: ok ({summary['variable']}, {summary['outcome']})")
        except (OSError, ValueError, json.JSONDecodeError) as error:
            failed = True
            print(f"{name}: {error}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
