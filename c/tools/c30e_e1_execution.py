"""Interpret the retained gated engines' accounting from the runner-owned log."""
import hashlib
import re

from c30e_e1_memory import MARKER

# Accepted v5 binaries are retained only as historical identity; new evidence
# must bind the 20261209 D3 candidate built from 8ae111e2.
ACCEPTED_V5_BINARIES = {
    "cpu": "301fa35e0de9da2197577ee12d1dec634bd68f9f44df3468af40589ee4c87281",
    "metal": "c35d9ec07b2cac36aebd60ca8a2c28df84fdeb1981b397e3ac927efd07daefb5",
}
PINNED_BINARIES = {
    "cpu": "301fa35e0de9da2197577ee12d1dec634bd68f9f44df3468af40589ee4c87281",
    "metal": "329e2275ad5cccc3e16e9369757007de33bb6d2582ee44b4efc3fd2caae6e643",
}
VERBOSE = "[qwen36 iq2] "
V1 = "[qwen36 c30e-e1-iq2] "
V2 = "[qwen36 c30e-e1-iq2-v2] "
EXPERT = "[qwen36] IQ2 expert path:"
KV = "[qwen36] KV cache: "
V2_COUNTS = (
    "SUBMITTED COMPLETED PUBLISHED CONSUMED DISCARDED_PUBLISHED "
    "COMPLETED_UNPUBLISHED ERROR UNKNOWN SUBMISSION_UNKNOWN PUBLICATION_UNKNOWN "
    "PUBLISHED_SLICE_UNKNOWN CPU_DONE CPU_RECOMPUTED CPU_DIRECT COMMANDS INJECTED"
).split()
EXPERT_COUNTS = set("attempts gpu type-ineligible not-registered dispatch-failed down-type batch-off".split())
DEVICE_ERROR = re.compile(
    rb"^\[metal\].*(?:command buffer.*(?:failed|error)|cmdbuf.*error|"
    rb"IQ2_XXS .*failed:|(?:device|queue).*(?:failed|error|unavailable))", re.I
)
D3_RECORD = re.compile(
    r"^\[qwen36 c30e-e1-d3\] phase=(\w+) layer=(\d+) expert=(\d+) rows=(\d+) "
    r"matrices=(\d+) inner=(\d+) commands=(\d+) dispatches=(\d+) "
    r"submitted_units=(\d+) completed_units=(\d+) published_units=(\d+) "
    r"consumed_units=(\d+) cpu_fallback_units=(\d+)$"
)


def parse_d3_line(line):
    match = D3_RECORD.fullmatch(line)
    if not match:
        raise ValueError("malformed gathered D3 record")
    (phase, layer, expert, rows, matrices, inner, commands, dispatches,
     submitted, completed, published, consumed, fallback) = match.groups()
    result = {"phase": phase, "layer": int(layer), "expert": int(expert),
              "rows": int(rows), "matrices": int(matrices), "inner": int(inner),
              "commands": int(commands), "dispatches": int(dispatches),
              "submitted_units": int(submitted), "completed_units": int(completed),
              "published_units": int(published), "consumed_units": int(consumed),
              "cpu_fallback_units": int(fallback)}
    units = 2 * result["rows"] * result["inner"]
    ncommands = (result["rows"] + 63) // 64
    if (phase != "prefill" or not 0 <= result["layer"] < 40 or
            not 0 <= result["expert"] < 256 or not 2 <= result["rows"] <= 64 or
            result["matrices"] != 2 or result["inner"] <= 0 or
            result["commands"] != ncommands or result["dispatches"] != 2 * ncommands or
            any(result[k] != units for k in ("submitted_units", "completed_units",
                                              "published_units", "consumed_units")) or
            result["cpu_fallback_units"] != 0):
        raise ValueError("gathered D3 accounting conservation failed")
    return result
PROHIBITED_LOG = re.compile(
    r"^\[(?:qpack|gpu|vk|cuda|metal test|qwen36 (?:mtp|lookup|spec gate))\]|"
    r"^\[metal\].*\b(?:residency set|untracked hazard|spinner)\b", re.I
)


def device_error_line(line):
    return DEVICE_ERROR.search(line) is not None


def fields(text):
    pairs = [token.split("=", 1) for token in text.split()]
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate accounting field")
    return result


def counts(record, names):
    values = {name: record[name] for name in names}
    if any(not re.fullmatch(r"[0-9]{1,20}", value) for value in values.values()):
        raise ValueError("invalid accounting count")
    return {name: int(value) for name, value in values.items()}


def phase_counts(record, phase, names):
    if phase not in record:
        return dict.fromkeys(names, 0)
    pairs = [token.split(":", 1) for token in record[phase].split("/")]
    values = dict(pairs)
    if list(values) != list(names) or len(pairs) != len(names):
        raise ValueError(f"malformed {phase} accounting")
    return counts(values, names)


def execution_evidence(log, monitor, core, binding):
    """Derive a run-wide verdict; no externally supplied outcome is an input."""
    raw = log.read_bytes()
    raw_lines = raw.splitlines()
    lines = [line.decode("utf-8", errors="replace") for line in raw_lines]
    cleanup = monitor["cleanup"]
    pid = cleanup.get("pid")
    metal = core["arm"] == "metal"
    positions = core["prefix"]["positions"]
    phases = ["prefill"]
    scored = positions - core["prefix"]["prompt_positions"]
    if scored > 1:
        phases.append("decode")
    excluded_phases = {"prefill", "decode", "verify", "unattributed"} - set(phases)
    expected_markers = ["loading"] + (["registration", "registered"] if metal else [])
    expected_markers += ["prefill", "prefill_complete"] + phases[1:] + ["teardown"]
    markers = [(i, int(m[1]), int(m[2]), m[3].decode())
               for i, line in enumerate(raw_lines) if (m := MARKER.fullmatch(line))]
    problems = []
    bounds = d3_bounds = None
    device_lines = [i + 1 for i, line in enumerate(raw_lines) if device_error_line(line)]
    prohibited_lines = [i + 1 for i, line in enumerate(lines) if PROHIBITED_LOG.search(line)]
    result = {"binding": {**binding, "pid": pid, "log_sha256": hashlib.sha256(raw).hexdigest()},
              "accounting_scope": "process_cumulative", "device_error_lines": device_lines,
              "prohibited_log_lines": prohibited_lines, "problems": problems, "qualified": False,
              "device_errors": bool(device_lines)}
    if (not cleanup.get("launched") or not pid or monitor["exit"] != 0 or monitor["stop"]
            or cleanup.get("signals") or cleanup.get("signal_errors")
            or cleanup.get("children_before_cleanup") != []
            or cleanup.get("live_children_after_signals") != [] or not binding["capture_sha256"]):
        problems.append("no clean owned execution and validated capture")
    if binding["binary_sha256"] != PINNED_BINARIES[core["arm"]] or core["mode"] != "target":
        problems.append("execution is not from the retained target binary/profile")
    if prohibited_lines:
        problems.append("prohibited path records in owned log")
    if (any(p != pid for _, _, p, _ in markers)
            or any(a[1] >= b[1] for a, b in zip(markers, markers[1:]))
            or [m[3] for m in markers] != expected_markers
            or monitor["engine_phases"] != expected_markers):
        problems.append("missing, foreign, out-of-order or prohibited process phase markers")
        bounds = None
    else:
        indices = {name: i for i, _, _, name in markers}
        # Cumulative accounting is read after prefill completion; path-specific
        # gathered D3 records must be emitted inside the prefill phase itself.
        bounds = (indices["prefill_complete"], indices["teardown"])
        d3_bounds = (indices["prefill"], indices["prefill_complete"])

    def record(tag, interval):
        entries = [(i, line[len(tag):].strip()) for i, line in enumerate(lines) if line.startswith(tag)]
        if len(entries) != 1 or (interval and not interval[0] < entries[0][0] < interval[1]):
            raise ValueError(f"missing, duplicate or misplaced {tag.strip()} record")
        return entries[0][1]

    d3_records = []
    seen_d3 = set()
    for line_number, line in enumerate(lines, 1):
        if line.startswith("[qwen36 c30e-e1-d3]"):
            match = D3_RECORD.fullmatch(line)
            if not match:
                problems.append(f"malformed gathered D3 record at line {line_number}")
                continue
            (phase, layer, expert, rows, matrices, inner, commands, dispatches,
             submitted, completed, published, consumed, cpu_fallback) = match.groups()
            record_fields = dict(phase=phase, layer=int(layer), expert=int(expert), rows=int(rows),
                                 matrices=int(matrices), inner=int(inner), commands=int(commands),
                                 dispatches=int(dispatches), submitted_units=int(submitted),
                                 completed_units=int(completed), published_units=int(published),
                                 consumed_units=int(consumed), cpu_fallback_units=int(cpu_fallback))
            expected_units = 2 * record_fields["rows"] * record_fields["inner"]
            expected_commands = (record_fields["rows"] + 63) // 64
            if (phase != "prefill" or record_fields["layer"] < 0 or record_fields["layer"] >= 40 or
                    record_fields["expert"] < 0 or record_fields["expert"] >= 256 or
                    record_fields["rows"] < 2 or record_fields["rows"] > 64 or
                    record_fields["matrices"] != 2 or record_fields["inner"] <= 0 or
                    record_fields["commands"] != expected_commands or
                    record_fields["dispatches"] != 2 * expected_commands or
                    any(record_fields[k] != expected_units for k in
                        ("submitted_units", "completed_units", "published_units", "consumed_units")) or
                    record_fields["cpu_fallback_units"] != 0):
                problems.append(f"gathered D3 accounting conservation failed at line {line_number}")
            if d3_bounds is None:
                problems.append("gathered D3 interval unavailable: incomplete phase markers")
            elif not (d3_bounds[0] < line_number - 1 < d3_bounds[1]):
                problems.append(f"gathered D3 record outside prefill interval at line {line_number}")
            identity = tuple(sorted(record_fields.items()))
            if identity in seen_d3:
                problems.append(f"duplicate gathered D3 record at line {line_number}")
            seen_d3.add(identity)
            d3_records.append(record_fields)
    result["gathered_d3"] = {"records": d3_records, "total_commands": sum(r["commands"] for r in d3_records),
                              "total_dispatches": sum(r["dispatches"] for r in d3_records),
                              "total_consumed_units": sum(r["consumed_units"] for r in d3_records)}

    try:
        nll = record("TF-NLL:", None)
        if not re.search(rf"\bover {scored} tokens \| ppl =", nll):
            problems.append("teacher-forced scoring coverage mismatch")
        kv = record(KV, (0, indices["prefill"]) if bounds else None)
        capacity = re.match(r"float16, [0-9.]+ GiB at ([0-9]+) positions(?: |$)", kv)
        if not capacity or int(capacity[1]) < positions:
            problems.append("CPU f16 KV record disagrees with the bound prefix")
        verbose_line = record(VERBOSE, bounds)
        legacy = fields(record(V1, bounds))
        if (legacy.get("units") != "output_row_dot_products"
                or counts(legacy, ("operations", "invalid"))["invalid"]
                or set(legacy) & excluded_phases):
            problems.append("invalid or prohibited legacy IQ2 accounting")
        totals = {phase: phase_counts(legacy, phase, ("GPU", "CPU", "DISCARDED_GPU"))
                  for phase in phases}
        result["legacy"] = totals
        if not metal:
            # The CPU-only binary doesn't compile v2, and some CPU IQ2 paths
            # don't emit v1 records. CPU placement follows from build identity.
            if (verbose_line != "requested=0 backend=unavailable in this build"
                    or any(line.startswith((V2, EXPERT, "[metal]")) for line in lines)
                    or any(p["GPU"] or p["DISCARDED_GPU"] for p in totals.values())):
                problems.append("CPU-only arm contains Metal activity")
        else:
            verbose = fields(verbose_line)
            terminal = fields(record(V2, bounds))
            regs = counts(legacy, ("registration_intervals", "registration_bytes", "registration_failed"))
            matrices = counts(verbose, ("eligible_matrices", "eligible_cpu_fallback_completed_matrices",
                                       "confirmed_dispatched_completed_host_matrices", "pending_cpu",
                                       "discarded_completed_gpu_row_dots"))
            result.update(registration=regs, matrices=matrices)
            if (verbose.get("requested") != "1" or verbose.get("backend_initialized") != "1"
                    or verbose.get("registration_state") != "1" or legacy.get("registration_state") != "1"
                    or not regs["registration_intervals"] or not regs["registration_bytes"]
                    or regs["registration_failed"]):
                problems.append("mapped Metal registration not demonstrated")
            pending = counts(terminal, ("invalid", "pending", "pending_published", "pending_consumer_unknown"))
            if (any(pending.values()) or terminal.get("coverage") != "bound_qwen_iq2_operations"
                    or terminal.get("units") != "output_row_dot_products"
                    or set(terminal) & excluded_phases
                    or counts(terminal, ("operations",)) != counts(legacy, ("operations",))):
                problems.append("invalid, unresolved or prohibited terminal IQ2 accounting")
            outcomes = {phase: phase_counts(terminal, phase, V2_COUNTS) for phase in phases}
            result["terminal"] = outcomes
            confirmed = matrices["confirmed_dispatched_completed_host_matrices"]
            fallback = matrices["eligible_cpu_fallback_completed_matrices"]
            expert = fields(record(EXPERT, (indices["teardown"], len(lines)) if bounds else None))
            expert = counts(expert, expert.keys())
            result["expert_path"] = expert
            if (set(expert) - EXPERT_COUNTS or not 0 < expert.get("gpu", 0) <= confirmed
                    or expert["gpu"] > expert.get("attempts", 0)
                    or any(expert.get(k, 0) for k in ("dispatch-failed", "not-registered", "batch-off"))
                    or fallback or matrices["pending_cpu"] or matrices["discarded_completed_gpu_row_dots"]
                    or matrices["eligible_matrices"] != confirmed + fallback):
                problems.append("unreconciled Metal dispatch or fallback")
            # Both Metal cells begin with an S=64 gathered prefill: prefill64
            # directly, cold end-192 as its first phase. D3 evidence is
            # therefore mandatory for either Metal workload group.
            if core.get("arm") == "metal" and core.get("shape", {}).get("end", 0) >= 64:
                if not d3_records:
                    problems.append("S=64 Metal arm has no path-specific gathered D3 consumer evidence")
                elif sum(r["consumed_units"] for r in d3_records) > totals["prefill"]["GPU"]:
                    problems.append("gathered D3 consumed units exceed reconciled prefill GPU units")
            for phase, p in outcomes.items():
                if p["ERROR"]:
                    result["device_errors"] = True
                if (not p["COMMANDS"] or p["COMMANDS"] > p["SUBMITTED"]
                        or not p["SUBMITTED"] == p["COMPLETED"] == p["PUBLISHED"] == p["CONSUMED"]
                        == totals[phase]["GPU"] > 0
                        or p["CPU_DONE"] != p["CPU_DIRECT"] + p["CPU_RECOMPUTED"]
                        or p["CPU_DONE"] != totals[phase]["CPU"] or totals[phase]["DISCARDED_GPU"]
                        or any(p[k] for k in (
                            "ERROR", "UNKNOWN", "SUBMISSION_UNKNOWN", "PUBLICATION_UNKNOWN",
                            "PUBLISHED_SLICE_UNKNOWN", "DISCARDED_PUBLISHED", "COMPLETED_UNPUBLISHED",
                            "CPU_RECOMPUTED", "INJECTED"))):
                    problems.append(f"{phase}: IQ2 terminal/publication/consumption conservation failed")
    except (ValueError, KeyError) as exc:
        problems.append(f"execution accounting unusable: {exc}")
    if result["device_errors"]:
        problems.append("device error evidence invalidates the campaign")
    result["qualified"] = not problems
    return result
