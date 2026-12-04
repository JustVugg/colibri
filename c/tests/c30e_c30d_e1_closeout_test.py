#!/usr/bin/env python3
"""Bounded privacy-schema controls and retained C30d r2 validation."""
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT = ROOT / "researchLogs/logs/colibri-c12-workloads/c30d_preflight.py"
COMPARE = ROOT / "researchLogs/logs/colibri-c12-workloads/c30d_compare.py"
R2 = ROOT / "researchLogs/logs/c30d-runtime-r2-20261202"

ALLOWED_KEYS = {
    "schema_version", "run_id", "request_id", "forward_id", "token_or_row",
    "layer", "phase", "task_id", "parent_task_id", "dependency_ids",
    "source_symbol", "clock_domain", "t_ns", "validity_flags", "drop_epoch",
}
INTEGER_FIELDS = {
    "schema_version", "forward_id", "token_or_row", "layer", "t_ns", "drop_epoch",
}
IDENTIFIER_FIELDS = {
    "run_id", "request_id", "task_id", "parent_task_id", "dependency_ids",
}
IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9._:/-]{1,128}\Z")
SOURCE_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}\Z")
FORBIDDEN_VALUES = (
    "prompt", "completion", "tool", "api_key", "authorization",
    "/users/", "qwen3.6-35b",
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def contains_forbidden(value):
    if isinstance(value, str):
        normalized = value.casefold()
        return any(token in normalized for token in FORBIDDEN_VALUES)
    if isinstance(value, dict):
        return any(contains_forbidden(key) or contains_forbidden(item)
                   for key, item in value.items())
    if isinstance(value, list):
        return any(contains_forbidden(item) for item in value)
    return False


def valid_value(key, value):
    if key == "schema_version":
        return type(value) is int and value == 1
    if key in INTEGER_FIELDS:
        return type(value) is int and value >= 0
    if key in IDENTIFIER_FIELDS:
        if key == "dependency_ids":
            return isinstance(value, list) and all(
                isinstance(item, str) and IDENTIFIER_PATTERN.fullmatch(item)
                for item in value)
        return isinstance(value, str) and IDENTIFIER_PATTERN.fullmatch(value) is not None
    if key == "phase":
        return isinstance(value, str) and value in {"prefill", "decode", "verify"}
    if key == "source_symbol":
        return isinstance(value, str) and SOURCE_PATTERN.fullmatch(value) is not None
    if key == "clock_domain":
        return isinstance(value, str) and value == "monotonic"
    if key == "validity_flags":
        return (isinstance(value, list) and
                all(isinstance(item, str) and
                    item in {"logical", "complete", "dropped", "unknown"}
                    for item in value))
    return False


def privacy_filter(record):
    return {
        key: value for key, value in record.items()
        if key in ALLOWED_KEYS and valid_value(key, value)
        and not contains_forbidden(value)
    }


def retained_c30d_control():
    on = R2 / "on"
    off = R2 / "off"
    on_timings = on / "timings.jsonl"
    off_timings = off / "timings.jsonl"
    manifest_path = on / "manifest.json"
    if not all(path.is_file() for path in (on_timings, off_timings, manifest_path)):
        return None, 0

    preflight = load_module("c30d_preflight", PREFLIGHT)
    preflight.failures.clear()
    preflight.checks = 0
    actual = preflight.runtime(str(on_timings))
    assert not preflight.failures, "; ".join(preflight.failures)
    assert actual["rows"] >= 6 and actual["instrumented"] > 0
    assert all(actual["present"][phase] > 0 for phase in ("prefill", "decode", "verify"))

    compare = load_module("c30d_compare", COMPARE)
    report = compare.accounting(
        compare.load_jsonl(str(on_timings)),
        compare.load_jsonl(str(off_timings)),
        json.loads(manifest_path.read_text()),
    )
    pattern = report["by_kind"]["pattern"]
    assert pattern["prefill_moe_envelope_share"] is not None
    assert pattern["decode_moe_envelope_share"] is not None
    assert pattern["verify_whole"] > 0
    reconciliation = report["s1_ledger"]
    assert reconciliation and all(
        row["residual"] >= -preflight.EPS for row in reconciliation
    ), "actual prompt envelope, router and shared ledger exceeds its timer"
    return actual, preflight.checks


def main():
    safe = {
        "schema_version": 1, "run_id": "run-1", "request_id": "r-1",
        "forward_id": 1, "token_or_row": 2, "layer": 12, "phase": "decode",
        "task_id": "r:1/f:1/l:12/t:moe.gu", "parent_task_id": "moe.whole",
        "dependency_ids": ["route/12"], "source_symbol": "moe_gq_run",
        "clock_domain": "monotonic", "t_ns": 1234,
        "validity_flags": ["logical"], "drop_epoch": 0,
    }
    assert privacy_filter(safe) == safe
    assert privacy_filter({**safe, "layer": True}) == {
        key: value for key, value in safe.items() if key != "layer"
    }
    assert privacy_filter({**safe, "unlisted": "safe"}) == safe
    assert "dependency_ids" not in privacy_filter(
        {**safe, "dependency_ids": "route/12"}
    )

    for field, sensitive in (
        ("run_id", "run-TOOL-1"),
        ("request_id", "request-COMPLETION-1"),
        ("task_id", "r:1/PROMPT"),
        ("parent_task_id", "r:1/AUTHORIZATION"),
        ("source_symbol", "api_key_hook"),
        ("dependency_ids", ["route/12/USERS/private"]),
    ):
        filtered = privacy_filter({**safe, field: sensitive})
        assert field not in filtered, f"sensitive allowlisted value survived: {field}"

    actual, checks = retained_c30d_control()
    retained = (f"actual_r2_rows={actual['rows']} runtime_checks={checks} "
                "envelope_reconciliation=actual_r2" if actual else
                "actual_r2=unavailable envelope_reconciliation=not_run")
    print("C30D_E1_CLOSEOUT schema_controls=bounded " + retained +
          " bounded_privacy=pass production_privacy=unqualified")


if __name__ == "__main__":
    main()
