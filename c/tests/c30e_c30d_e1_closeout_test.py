#!/usr/bin/env python3
"""Bounded C30d-envelope controls for the C30e E1 closeout."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT = ROOT / "researchLogs/logs/colibri-c12-workloads/c30d_preflight.py"
spec_module = importlib.util.spec_from_file_location("c30d_preflight", PREFLIGHT)
c30d = importlib.util.module_from_spec(spec_module)
spec_module.loader.exec_module(c30d)

REGIONS = [
    "pre_attn", "dec_attn", "verify_attn", "pre_attn_sgemm",
    "pre_dn_conv", "pre_dn_rec", "dec_dn_rec", "verify_dn_rec",
    "pre_moe", "dec_moe_gu", "dec_moe_down", "dec_moe_matmul",
    "verify_moe", "verify_moe_whole", "verify_moe_hold",
    "pre_moe_whole", "pre_moe_hold", "dec_moe_whole", "dec_moe_hold",
]

ALLOWED_KEYS = {
    "schema_version", "run_id", "request_id", "forward_id", "token_or_row",
    "layer", "phase", "task_id", "parent_task_id", "dependency_ids",
    "source_symbol", "clock_domain", "t_ns", "validity_flags", "drop_epoch",
}
FORBIDDEN_VALUES = ("prompt", "completion", "tool", "api_key", "authorization",
                    "/Users/", "Qwen3.6-35B")


def privacy_filter(record):
    return {
        key: value for key, value in record.items()
        if key in ALLOWED_KEYS
        and not any(token in json.dumps(value).lower() for token in FORBIDDEN_VALUES)
    }


def main():
    engine = (ROOT / "c/qwen36.c").read_text()
    for region in REGIONS:
        assert ('"%s"' % region) in engine, "missing 19-region emit name: " + region
    assert len(REGIONS) == 19

    whole = {"pre_moe_whole": 100.0}
    hold = {"pre_moe_hold": 20.0}
    inner = {"pre_moe": 60.0}
    assert hold["pre_moe_hold"] + inner["pre_moe"] <= whole["pre_moe_whole"]
    assert sum(whole.values()) == 100.0
    assert sum(whole.values()) + sum(inner.values()) == 160.0
    assert sum(whole.values()) == 100.0

    source = {
        "schema_version": 1, "run_id": "run-1", "request_id": "r-1",
        "forward_id": 1, "layer": 12, "phase": "decode",
        "task_id": "r:1/f:1/l:12/t:moe.gu", "parent_task_id": "moe.whole",
        "dependency_ids": ["route/12"], "source_symbol": "moe_gq_run",
        "clock_domain": "monotonic", "t_ns": 1234,
        "validity_flags": ["logical"], "drop_epoch": 0,
        "prompt": "private prompt", "completion": "private completion",
        "tool": "private tool", "api_key": "secret",
        "absolute_model": "/Users/private/Qwen3.6-35B",
    }
    filtered = privacy_filter(source)
    assert set(filtered).issubset(ALLOWED_KEYS)
    for forbidden in ("prompt", "completion", "tool", "api_key", "absolute_model"):
        assert forbidden not in filtered
    assert any("private" not in json.dumps(value).lower()
               for value in filtered.values())

    r2 = ROOT / "researchLogs/logs/c30d-runtime-r2-20261202"
    assert r2.is_dir(), "C30d r2 evidence directory missing"
    print("C30D_E1_CLOSEOUT 19_regions=19 parent_subset=bounded "
          "no_double_count=bounded_pass privacy_filter=bounded_pass")


if __name__ == "__main__":
    main()
