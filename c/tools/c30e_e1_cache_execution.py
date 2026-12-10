#!/usr/bin/env python3
"""Effective-execution evidence for the R2/R3a cache-diagnostic arms.

A scoped adaptation of c30e_e1_execution for the separately bound
cache-diagnostic binaries. It never accepts an IQ2 report marker on its own:
CPU exclusion, Metal dispatch/completion/publication/consumption conservation,
positive gathered D3 for cold Metal prefill, complete phase markers (including
teardown), the fixed cache step events and device-error absence are all
required from the owned log.

A warm hit is audited as a hit: prefill markers, prefill GPU units, gathered
D3 and prefill accounting must be absent, never reported as a skipped but
"successful" prefill execution. Only fixed problem labels leave this module;
no line text, payload or digest is serialized here.
"""
import hashlib
import re

from c30e_e1_execution import (
    EXPERT, KV, V1, V2, V2_COUNTS, EXPERT_COUNTS, VERBOSE,
    D3_RECORD, PROHIBITED_LOG, counts, device_error_line, fields,
    parse_d3_line, phase_counts,
)
from c30e_e1_memory import MARKER
from c30e_e1_cache_accounting import parse_events

KV_CAPACITY = re.compile(r"float16, [0-9.]+ GiB at ([0-9]+) positions(?: |$)")


def _record(lines, tag, interval=None):
    entries = [(i, line[len(tag):].strip()) for i, line in enumerate(lines)
               if line.startswith(tag)]
    if len(entries) != 1 or (interval and not interval[0] < entries[0][0] < interval[1]):
        raise ValueError(f"missing, duplicate or misplaced {tag.strip()}")
    return entries[0][1]


def _d3(lines):
    records = []
    for line in lines:
        if line.startswith("[qwen36 c30e-e1-d3]"):
            if not D3_RECORD.fullmatch(line):
                raise ValueError("malformed gathered D3 record")
            records.append((line, parse_d3_line(line)))
    return records


def evidence(log, monitor, *, arm, kind, binary_sha256, captures, positions=66):
    """Return {qualified, problems, phases, d3_records, device_errors}.

    ``captures`` maps expected capture name -> sha256 (owned, validated files).
    """
    raw = log.read_bytes()
    lines = [line.decode("utf-8", errors="replace") for line in raw.splitlines()]
    problems = []
    metal = arm == "metal"
    expected = (["loading"] + (["registration", "registered"] if metal else [])
                + ([] if kind == "warm_on" else ["prefill", "prefill_complete"])
                + ["decode", "teardown"])
    cleanup = monitor.get("cleanup") or {}
    pid = cleanup.get("pid")
    device_lines = [i + 1 for i, b in enumerate(raw.splitlines()) if device_error_line(b)]
    prohibited = [i + 1 for i, line in enumerate(lines) if PROHIBITED_LOG.search(line)]
    result = {
        "arm": arm, "kind": kind, "binary_sha256": binary_sha256,
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "capture_sha256": dict(captures), "expected_phases": expected,
        "device_error_lines": len(device_lines),
        "prohibited_log_lines": len(prohibited), "d3_records": 0,
        "qualified": False, "problems": problems,
    }
    if (not cleanup.get("launched") or not pid or monitor.get("exit") != 0
            or monitor.get("stop") or cleanup.get("signals")
            or cleanup.get("signal_errors")
            or cleanup.get("children_before_cleanup") != []
            or cleanup.get("live_children_after_signals") != []):
        problems.append("monitor_not_clean")
    if device_lines:
        problems.append("device_error_in_log")
    if prohibited:
        problems.append("prohibited_path_in_log")
    if not isinstance(binary_sha256, str) or len(binary_sha256) != 64:
        problems.append("binary_binding_missing")
    if not captures or any(not isinstance(v, str) or len(v) != 64
                           for v in captures.values()):
        problems.append("captures_not_bound")

    markers = [(i, int(m[1]), int(m[2]), m[3].decode())
               for i, line in enumerate(raw.splitlines()) if (m := MARKER.fullmatch(line))]
    if (any(p != pid for _, _, p, _ in markers)
            or any(a[1] >= b[1] for a, b in zip(markers, markers[1:]))
            or [m[3] for m in markers] != expected
            or monitor.get("engine_phases") != expected):
        problems.append("phase_markers_incomplete")
        bounds = d3_bounds = None
    else:
        indices = {name: i for i, _, _, name in markers}
        bounds = (indices["decode"] if kind == "warm_on" else indices["prefill_complete"],
                  indices["teardown"])
        d3_bounds = ((indices["prefill"], indices["prefill_complete"])
                     if "prefill" in indices else None)

    # Fixed C30E_CACHE_QUAL step events are independent of the report markers.
    events = parse_events("\n".join(lines))
    names = [e[0] for e in events]
    by_name = {name: (a, b) for name, a, b in events}
    if by_name.get("end65_captured") != (65, 65) or by_name.get("end66_captured") != (66, 66):
        problems.append("continuation_step_events_missing")
    if kind == "warm_on":
        if by_name.get("restore_done", (0, 0))[0] != 64 or "post_restore_captured" not in names:
            problems.append("warm_restore_not_demonstrated")
        if "pre_store_captured" in names or "cold_reset_after_restore_miss" in names:
            problems.append("warm_miss_branch_taken")
    else:
        if "restore_done" in names or by_name.get("pre_store_captured") != (64, 64) \
                or "store_done" not in names:
            problems.append("cold_store_events_missing")

    d3 = []
    try:
        d3 = _d3(lines)
    except ValueError:
        problems.append("malformed_gathered_d3_record")
    result["d3_records"] = len(d3)
    for line, _ in d3:
        if d3_bounds is None or not (d3_bounds[0] < lines.index(line) < d3_bounds[1]):
            problems.append("gathered_d3_outside_prefill")
    if metal and kind != "warm_on":
        if not d3 or sum(r["consumed_units"] for _, r in d3) <= 0:
            problems.append("cold_metal_prefill_d3_missing")
    if kind == "warm_on" and d3:
        problems.append("warm_claims_prefill_execution")
    if not metal and d3:
        problems.append("cpu_contains_metal_d3")

    try:
        verbose = _record(lines, VERBOSE, bounds)
        legacy = fields(_record(lines, V1, bounds))
        if (legacy.get("units") != "output_row_dot_products"
                or counts(legacy, ("operations", "invalid"))["invalid"]):
            problems.append("invalid_legacy_iq2_accounting")
        phases = ["decode"] if kind == "warm_on" else ["prefill", "decode"]
        if any(p in legacy for p in ("verify", "unattributed")):
            problems.append("prohibited_phase_in_accounting")
        totals = {p: phase_counts(legacy, p, ("GPU", "CPU", "DISCARDED_GPU"))
                  for p in phases}
        if kind == "warm_on" and "prefill" in legacy:
            problems.append("warm_claims_prefill_execution")
        # Q36_EXEC_PROFILE (not Q36_E1_ACCOUNTING) gates phase-specific
        # records: CPU-only paths legitimately omit prefill counters, as in
        # the qualified c30e_e1_execution. Metal cold arms must still carry
        # mandatory prefill accounting.
        if metal and "prefill" not in legacy and kind != "warm_on":
            problems.append("cold_prefill_accounting_missing")
        kv = _record(lines, KV, (0, indices.get("prefill", indices["teardown"]))
                     if bounds else None)
        cap = KV_CAPACITY.match(kv)
        if not cap or int(cap[1]) < positions:
            problems.append("kv_record_disagrees_with_prefix")

        if not metal:
            if (verbose != "requested=0 backend=unavailable in this build"
                    or any(line.startswith((V2, EXPERT, "[metal]")) for line in lines)
                    or any(p["GPU"] or p["DISCARDED_GPU"] for p in totals.values())):
                problems.append("cpu_contains_metal_activity")
        else:
            vfields = fields(verbose)
            regs = counts(legacy, ("registration_intervals", "registration_bytes",
                                   "registration_failed"))
            if (vfields.get("requested") != "1"
                    or vfields.get("backend_initialized") != "1"
                    or vfields.get("registration_state") != "1"
                    or legacy.get("registration_state") != "1"
                    or not regs["registration_intervals"] or not regs["registration_bytes"]
                    or regs["registration_failed"]):
                problems.append("metal_registration_not_demonstrated")
            terminal = fields(_record(lines, V2, bounds))
            pending = counts(terminal, ("invalid", "pending", "pending_published",
                                        "pending_consumer_unknown"))
            if (any(pending.values()) or {"verify", "unattributed"} & terminal.keys()
                    or terminal.get("coverage") != "bound_qwen_iq2_operations"
                    or terminal.get("units") != "output_row_dot_products"
                    or counts(terminal, ("operations",)) != counts(legacy, ("operations",))):
                problems.append("terminal_iq2_accounting_unresolved")
            outcomes = {p: phase_counts(terminal, p, V2_COUNTS) for p in phases}
            if kind == "warm_on" and "prefill" in terminal:
                problems.append("warm_claims_prefill_execution")
            for phase, p in outcomes.items():
                if (not p["COMMANDS"] or p["COMMANDS"] > p["SUBMITTED"]
                        or not (p["SUBMITTED"] == p["COMPLETED"] == p["PUBLISHED"]
                                == p["CONSUMED"] == totals[phase]["GPU"] > 0)
                        or p["CPU_DONE"] != p["CPU_DIRECT"] + p["CPU_RECOMPUTED"]
                        or p["CPU_DONE"] != totals[phase]["CPU"]
                        or totals[phase]["DISCARDED_GPU"]
                        or any(p[k] for k in ("ERROR", "UNKNOWN", "SUBMISSION_UNKNOWN",
                                              "PUBLICATION_UNKNOWN", "PUBLISHED_SLICE_UNKNOWN",
                                              "DISCARDED_PUBLISHED", "COMPLETED_UNPUBLISHED",
                                              "CPU_RECOMPUTED", "INJECTED"))):
                    problems.append(f"{phase}_conservation_failed")
            matrices = counts(vfields, (
                "eligible_matrices", "eligible_cpu_fallback_completed_matrices",
                "confirmed_dispatched_completed_host_matrices", "pending_cpu",
                "discarded_completed_gpu_row_dots"))
            expert_fields = fields(_record(lines, EXPERT,
                                           (indices["teardown"], len(lines)) if bounds else None))
            expert = counts(expert_fields, expert_fields.keys())
            confirmed = matrices["confirmed_dispatched_completed_host_matrices"]
            # Frozen V3: unfused S=1 try2_act submits one GEMV per matrix,
            # 512 outputs per GEMV, eight expert pairs per eligible layer call.
            # Only multi_w_raw increments the expert-path gpu counter.
            commands = outcomes["decode"]["COMMANDS"]
            gpu = expert.get("gpu", 0)
            gpu_layers, partial = divmod(commands, 2 * 8)
            # This checkpoint has 39 IQ2 gate/up layers and one non-IQ2
            # layer per forward, with two decode forwards in every V3 arm.
            if (gpu_layers != 2 * 39 or partial
                    or outcomes["decode"]["CONSUMED"] != commands * 512
                    or outcomes["decode"]["CPU_DONE"] or commands > confirmed):
                problems.append("decode_gate_up_dispatch_inconsistent")
            if kind == "warm_on":
                # All process totals are decode-only on a hit. Zero reasons
                # (including gpu) are omitted from the expert-path report.
                if (gpu or confirmed != commands
                        or counts(legacy, ("operations",))["operations"] * 2 != commands
                        or counts(vfields, ("gq_moe_iq2_gu_matrices_read",))[
                            "gq_moe_iq2_gu_matrices_read"] != commands
                        or expert.get("attempts") != 80 * 2 * 8
                        or expert.get("down-type") != 80
                        or expert.get("type-ineligible", 0) != 80 - gpu_layers):
                    problems.append("warm_decode_dispatch_unreconciled")
            elif gpu <= 0:
                problems.append("cold_expert_gpu_missing")
            if (set(expert) - EXPERT_COUNTS or gpu > confirmed
                    or gpu > expert.get("attempts", 0)
                    or any(expert.get(k, 0) for k in ("dispatch-failed", "not-registered",
                                                      "batch-off"))
                    or matrices["eligible_cpu_fallback_completed_matrices"]
                    or matrices["pending_cpu"]
                    or matrices["discarded_completed_gpu_row_dots"]
                    or matrices["eligible_matrices"] != confirmed):
                problems.append("metal_dispatch_unreconciled")
            if ("prefill" in totals and d3
                    and sum(r["consumed_units"] for _, r in d3) > totals["prefill"]["GPU"]):
                problems.append("d3_exceeds_prefill_gpu_units")
            if not problems:
                result["decode_gpu_layer_calls"] = gpu_layers
    except (ValueError, KeyError, IndexError) as exc:
        problems.append(f"execution_accounting_unusable:{type(exc).__name__}")

    result["qualified"] = not problems
    return result
