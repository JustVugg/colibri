#!/usr/bin/env python3
"""R3a scoped C30d accounting for the R2/R3a cache arms.

Parses the candidate exec ledger (`exec_<region>_<metric>=...` tokens on
the q36_exec_emit line) and the diagnostic C30E_CACHE_QUAL event stream
from one arm log, reconciles prefill/decode/cache stages independently,
and enumerates every old r2 assertion (42 offline + 15 runtime from
c30d_preflight) with its disposition in this ordinary-profile scope:
applies / applies_with_cache_expectation / excluded with reviewer reason /
incomplete. Old EPS (1e-6), serial tolerances (capacity==wall within
1e-5, body==0 within 1e-9) and residual rules are unchanged from
c30d_preflight; nothing here is presented as a new 57/57.

Mandatory region coverage and expected call counts are enforced before any
numerical check; a missing required region fails. A closed bypass allowlist
covers batched-prefill DeltaNet, the S==1 fallback and Metal IQ2 dispatch
bypasses, the last only with positive effective-execution evidence.

Cache expectations are explicit: a warm hit must show NO prefill ledger
activity (skipped prefill is absent, not a successful prefill), a cold
arm must show it, verify regions must be absent everywhere (speculation
disabled), and the OFF control must carry no exec tokens at all.
"""
import argparse
import json
import re
import sys
from pathlib import Path

REGIONS = ("pre_attn", "dec_attn", "verify_attn", "pre_attn_sgemm",
           "pre_dn_conv", "pre_dn_rec", "dec_dn_rec", "verify_dn_rec",
           "pre_moe", "dec_moe_gu", "dec_moe_down", "dec_moe_matmul",
           "verify_moe", "verify_moe_whole", "verify_moe_hold",
           "pre_moe_whole", "pre_moe_hold", "dec_moe_whole", "dec_moe_hold")
METRICS = ("calls", "wall_s", "capacity_s", "body_s", "worker_min_s",
           "worker_max_s", "workers", "team_min", "team_max")
SERIAL_REGIONS = ("pre_moe_whole", "pre_moe_hold", "verify_moe_whole",
                  "verify_moe_hold", "dec_moe_whole", "dec_moe_hold",
                  "pre_attn_sgemm")
PARALLEL_REGIONS = ("pre_attn", "verify_attn", "dec_attn", "pre_moe",
                    "verify_moe", "dec_moe_gu", "dec_moe_down",
                    "dec_dn_rec", "verify_dn_rec", "dec_moe_matmul")
EPS = 1e-6          # unchanged from c30d_preflight
LAYERS = 40
DN_LAYERS = 30
ATTN_LAYERS = 10
# The diagnostic seed has one 64-token prefill forward and two S=1
# continuation forwards (ends 65 and 66). These are expected counts, not new
# tolerances; the old EPS/serial/residual criteria below are unchanged.
PREFILL_FORWARDS = 1
DECODE_FORWARDS = 2
# A required region must have calls > 0 and complete telemetry; its absence is
# never silently accepted. The bypass set is closed and carries fixed reasons:
# a Metal IQ2 dispatch/consumption bypass is allowed only with positive
# effective-execution evidence, otherwise it is missing evidence.
REQUIRED_ALWAYS = ("dec_attn", "dec_moe_whole", "dec_moe_hold", "dec_dn_rec")
REQUIRED_COLD = ("pre_moe_whole", "pre_moe_hold")
REQUIRED_CPU_ONLY = ("pre_moe", "dec_moe_gu", "dec_moe_down")
METAL_BYPASS_REGIONS = REQUIRED_CPU_ONLY
LEGITIMATE_ABSENT = {
    "pre_attn": "prompt attention may take the serial sgemm path; the sum with pre_attn_sgemm is checked",
    "pre_attn_sgemm": "accelerate prompt path may be bypassed; the sum with pre_attn is checked",
    "pre_dn_conv": "batched prompt DeltaNet path books no per-row convolution",
    "pre_dn_rec": "batched prompt DeltaNet path books no per-row recurrence",
    "dec_moe_matmul": "S==1 decode kernel succeeded; the generic fallback did not run",
}

EXEC_TOKEN = re.compile(
    r"exec_([a-z_]+?)_(calls|wall_s|capacity_s|body_s|worker_min_s|"
    r"worker_max_s|workers|team_min|team_max)=(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
EVENT_LINE = re.compile(r"C30E_CACHE_QUAL ([a-z][a-z0-9_]*) (-?\d+) (-?\d+)")
D3_LINE = re.compile(r"\[qwen36 c30e-e1-d3\] ([^\n]*)")
V2_PREFILL = re.compile(
    r"prefill=SUBMITTED:(\d+)/COMPLETED:(\d+)/PUBLISHED:(\d+)/CONSUMED:(\d+)/"
    r"DISCARDED_PUBLISHED:(\d+)/COMPLETED_UNPUBLISHED:(\d+)/ERROR:(\d+)/UNKNOWN:(\d+)/"
    r"SUBMISSION_UNKNOWN:(\d+)/PUBLICATION_UNKNOWN:(\d+)/PUBLISHED_SLICE_UNKNOWN:(\d+)/"
    r"CPU_DONE:(\d+)/CPU_RECOMPUTED:(\d+)/CPU_DIRECT:(\d+)/COMMANDS:(\d+)/INJECTED:(\d+)")


def parse_exec(log_text):
    """-> (instrumented, {region: {metric: value}}) from the emit line(s)."""
    regions = {}
    instrumented = False
    for line in log_text.splitlines():
        if "exec_profile=1" in line:
            instrumented = True
        for region, metric, value in EXEC_TOKEN.findall(line):
            if region in REGIONS:
                regions.setdefault(region, {})[metric] = float(value)
    return instrumented, regions


def parse_events(log_text):
    return [(name, int(a), int(b)) for name, a, b in EVENT_LINE.findall(log_text)]


def parse_metal_bypass(log_text):
    """Independently derive the number of gate/up CPU hooks bypassed by Metal.

    Source of truth (not subtraction from the CPU expectation):
      * one c30e-e1-d3 record per successful gathered multi-row Metal gate/up
        expert (2 matrices, conservation checked at emission);
      * the iq2-v2 prefill COMMANDS/SUBMITTED telemetry: a gathered expert emits
        `commands` dispatches (one per 64-row chunk), a single-row try2_act
        expert emits exactly two observes (gate, up);
      * the expert-path `gpu` counter counts *matrices*, not experts/hooks.

    Returns fixed labels only; the counts stay in the private report.
    """
    problems = []
    d3 = []
    for line in log_text.splitlines():
        if not line.startswith("[qwen36 c30e-e1-d3]"):
            continue
        m = D3_LINE.match(line)
        if not m:
            problems.append("d3_malformed")
            continue
        f = dict(re.findall(r"([a-z_]+)=([A-Za-z0-9_]+)", m.group(1)))
        try:
            need = ("phase", "layer", "expert", "rows", "matrices", "inner",
                    "commands", "dispatches", "submitted_units", "completed_units",
                    "published_units", "consumed_units", "cpu_fallback_units")
            if not all(k in f for k in need):
                raise ValueError("d3 fields")
            r = {k: (v if k == "phase" else int(v)) for k, v in f.items()}
        except (ValueError, KeyError):
            problems.append("d3_malformed")
            continue
        if r["phase"] != "prefill" or r["matrices"] != 2 or r["rows"] < 2 \
                or r["inner"] <= 0 or r["commands"] != (r["rows"] + 63) // 64 \
                or r["dispatches"] != 2 * r["commands"] \
                or r["cpu_fallback_units"] != 0 \
                or not (r["submitted_units"] == r["completed_units"] ==
                        r["published_units"] == r["consumed_units"] ==
                        2 * r["rows"] * r["inner"]):
            problems.append("d3_conservation_failed")
            continue
        d3.append(r)
    if not d3:
        problems.append("bypass_evidence_absent")
    pairs = [(r["layer"], r["expert"]) for r in d3]
    if len(pairs) != len(set(pairs)):
        problems.append("d3_duplicate_expert")
    inners = {r["inner"] for r in d3}
    if len(inners) != 1:
        problems.append("d3_inner_disagrees")
    inner = inners.pop() if len(inners) == 1 else 0
    v2 = None
    for line in log_text.splitlines():
        m = V2_PREFILL.search(line)
        if m:
            v2 = [int(x) for x in m.groups()]
            break
    if v2 is None:
        problems.append("v2_prefill_absent")
        return {"valid": False, "problems": problems, "gathered_experts": len(d3),
                "single_row_experts": 0, "verified_bypassed_experts": 0}
    (sub, comp, pub, cons, discarded, unpublished, error, unknown,
     sub_unknown, pub_unknown, slice_unknown, cpu_done, cpu_recomputed,
     cpu_direct, commands, injected) = v2
    # A usable V2 ledger: complete GPU conservation, no pending/unknown/CPU
    # recomputation, otherwise the command arithmetic cannot be trusted.
    if (sub != comp or comp != pub or pub != cons or sub <= 0
            or any((discarded, unpublished, error, unknown, sub_unknown,
                    pub_unknown, slice_unknown, cpu_done, cpu_recomputed,
                    cpu_direct, injected))):
        problems.append("v2_prefill_not_conserved")
    pending = re.search(r"\bpending=(\d+)", log_text)
    if pending is None or int(pending.group(1)) != 0:
        problems.append("v2_pending_unresolved")
    d3_commands = sum(r["commands"] for r in d3)
    d3_units = sum(r["submitted_units"] for r in d3)
    remaining_commands = commands - d3_commands
    if remaining_commands < 0 or remaining_commands % 2:
        problems.append("command_matrix_conversion_failed")
    single = max(0, remaining_commands // 2)
    remaining_units = sub - d3_units
    if inner and remaining_units != 2 * single * inner:
        problems.append("unit_expert_conversion_failed")
    gpu_matrices = None
    for line in log_text.splitlines():
        if "IQ2 expert path:" in line:
            m = re.search(r"\bgpu=(\d+)", line)
            if m:
                gpu_matrices = int(m.group(1))
                break
    # `gpu` counts matrices (2 per gathered expert's dispatch), not experts.
    if gpu_matrices is None or gpu_matrices != 2 * d3_commands:
        problems.append("gpu_matrix_conversion_failed")
    return {"valid": not problems, "problems": problems,
            "gathered_experts": len(d3), "d3_commands": d3_commands,
            "d3_submitted_units": d3_units, "inner": inner,
            "single_row_experts": single, "verified_bypassed_experts": len(d3) + single}


def _on(regions, reg):
    return regions.get(reg, {}).get("calls", 0) > 0


def _complete(regions, reg):
    return all(regions.get(reg, {}).get(k) is not None for k in METRICS)


def coverage_problems(kind, regions, arm=None, execution_qualified=False,
                      bypass_evidence=None):
    problems = []
    required = set(REQUIRED_ALWAYS)
    if kind == "cold_on":
        required |= set(REQUIRED_COLD)
    if kind != "cold_off" and arm == "cpu":
        required |= {"dec_moe_gu", "dec_moe_down"}
        if kind == "cold_on":
            required.add("pre_moe")
    for reg in sorted(required):
        if not _on(regions, reg):
            problems.append("missing:" + reg)
        elif not _complete(regions, reg):
            problems.append("incomplete:" + reg)
    if kind != "cold_off":
        if arm == "metal":
            for reg in METAL_BYPASS_REGIONS:
                if reg == "pre_moe" and kind == "warm_on":
                    continue  # a warm hit has no prefill at all
                if not _on(regions, reg):
                    # Absence alone (or execution_qualified alone) is never
                    # proof of a bypass: the D3/V2 counters must establish it.
                    if not (bypass_evidence or {}).get("valid"):
                        problems.append("unverified_metal_bypass:" + reg)
        if kind == "warm_on":
            for reg in sorted(r for r in REGIONS if r.startswith("pre_")):
                if _on(regions, reg):
                    problems.append("warm_prefill_present:" + reg)
        for reg in sorted(r for r in REGIONS if r.startswith("verify_")):
            if _on(regions, reg):
                problems.append("verify_region_present:" + reg)
    return problems


def count_problems(kind, regions):
    """Expected call counts for the fixed seed; fixed labels only."""
    def calls(reg):
        return int(regions.get(reg, {}).get("calls", 0))

    problems = []
    expected_decode = {"dec_attn": ATTN_LAYERS * DECODE_FORWARDS,
                       "dec_moe_whole": LAYERS * DECODE_FORWARDS,
                       "dec_dn_rec": DN_LAYERS * DECODE_FORWARDS}
    for reg, expected in sorted(expected_decode.items()):
        if calls(reg) != expected:
            problems.append(f"unexpected_count:{reg}")
    if kind == "cold_on":
        if (calls("pre_attn") + calls("pre_attn_sgemm")
                != ATTN_LAYERS * PREFILL_FORWARDS):
            problems.append("unexpected_count:pre_attn_total")
        if calls("pre_moe_whole") != LAYERS * PREFILL_FORWARDS:
            problems.append("unexpected_count:pre_moe_whole")
    return problems


def reconcile(kind, instrumented, regions, events, iq2_present=True,
              arm=None, execution_qualified=False, bypass_evidence=None):
    """kind: cold_on | cold_off | warm_on. Returns check list; every entry
    is {id, pass} with fixed ids only (values stay in the private report)."""
    if kind not in ("cold_on", "cold_off", "warm_on"):
        raise ValueError("unknown arm kind")
    checks = []

    def add(cid, ok):
        checks.append({"id": cid, "pass": bool(ok)})

    on = kind != "cold_off"
    add("profiling_switch_matches_kind", instrumented == on)
    names = [e[0] for e in events]
    ev = {name: (a, b) for name, a, b in events}

    # Cache stage events.
    if kind == "warm_on":
        add("restore_hit_64", ev.get("restore_done", (0, 0))[0] == 64)
        add("post_restore_captured", "post_restore_captured" in names)
        add("no_cold_reset_after_miss", "cold_reset_after_restore_miss" not in names)
        add("no_prefix_forward_capture", "pre_store_captured" not in names)
    else:
        add("no_restore_attempt", "restore_done" not in names)
        add("pre_store_captured_64", ev.get("pre_store_captured", (0, 0)) == (64, 64))
        add("store_done", "store_done" in names)
    add("end65_captured", ev.get("end65_captured", (0, 0)) == (65, 65))
    add("end66_captured", ev.get("end66_captured", (0, 0)) == (66, 66))
    add("event_order_prefix_before_continuation",
        not names or names.index("end65_captured") >
        (names.index("post_restore_captured") if "post_restore_captured" in names
         else names.index("store_done") if "store_done" in names else -1))

    if not on:
        add("off_control_no_exec_regions", not regions)
        add("iq2_accounting_present", iq2_present)
        return {"kind": kind, "pass": all(c["pass"] for c in checks), "checks": checks}

    # Mandatory coverage and expected counts (fixed labels only). A missing
    # required region now fails instead of being skipped by the old
    # "only where present" numerical rules.
    coverage = coverage_problems(kind, regions, arm, execution_qualified,
                                 bypass_evidence)
    counts = count_problems(kind, regions)
    add("mandatory_region_coverage", not coverage)
    add("expected_region_counts", not counts)

    # Prefill expectation differs by cache outcome -- never both "pass".
    prefill_on = any(_on(regions, r) for r in REGIONS if r.startswith("pre_"))
    verify_on = any(_on(regions, r) for r in REGIONS if r.startswith("verify_"))
    if kind == "warm_on":
        add("cache_hit_prefill_absent", not prefill_on)
    else:
        add("cold_prefill_present", prefill_on)
    add("verify_absent_speculation_off", not verify_on)
    add("decode_present", any(_on(regions, r) for r in REGIONS if r.startswith("dec_")))

    # Serial regions: old rules unchanged (only where present).
    serial_ok = True
    for reg in SERIAL_REGIONS:
        if not _on(regions, reg):
            continue
        if not _complete(regions, reg):
            serial_ok = False
            continue
        r = regions[reg]
        serial_ok &= r["wall_s"] > 0
        serial_ok &= abs(r["capacity_s"] - r["wall_s"]) <= 1e-5
        serial_ok &= abs(r["body_s"]) <= 1e-9
        serial_ok &= r["workers"] == 0
        serial_ok &= r["team_min"] == 1 and r["team_max"] == 1
    add("serial_regions_old_rules", serial_ok)

    # Parallel-region inequalities where present; the multi-worker >=2
    # assertion itself is excluded (pinned OMP=1), see enumeration.
    parallel_ok = True
    for reg in PARALLEL_REGIONS:
        if not _on(regions, reg):
            continue
        if not _complete(regions, reg):
            parallel_ok = False
            continue
        r = regions[reg]
        parallel_ok &= r["wall_s"] > 0 and r["capacity_s"] > 0 and r["body_s"] > 0
        parallel_ok &= r["workers"] <= r["team_max"]
        parallel_ok &= r["body_s"] <= r["capacity_s"] + EPS
        parallel_ok &= r["capacity_s"] <= r["wall_s"] * r["team_max"] + EPS
        parallel_ok &= r["capacity_s"] >= r["wall_s"] * r["team_min"] - EPS
        parallel_ok &= r["worker_min_s"] <= r["worker_max_s"] + EPS
        parallel_ok &= r["worker_max_s"] <= r["wall_s"] + EPS
    add("parallel_regions_inequalities_omp1_scope", parallel_ok)
    add("telemetry_complete_for_present_regions",
        all(_complete(regions, r) for r in REGIONS if _on(regions, r)))

    # Nested subsets (hold/inner inside whole envelopes), old rule.
    nested_ok = True
    for whole, parts in (("pre_moe_whole", ("pre_moe_hold", "pre_moe")),
                         ("dec_moe_whole", ("dec_moe_hold", "dec_moe_gu", "dec_moe_down"))):
        if _on(regions, whole):
            inner = sum(regions[p]["wall_s"] for p in parts if _on(regions, p))
            nested_ok &= inner <= regions[whole]["wall_s"] + EPS
    add("nested_subsets_within_envelopes", nested_ok)

    # Mode relations (verify sub-relations excluded: speculation off).
    # Authoritative C30d contract (c30d_preflight.py): pre_moe_calls ==
    # 2 * pre_moe_hold_calls. The inner `pre_moe` region is booked by the
    # gate+up and down matmul hooks (Q36_EXEC_MOE_HOOKS in ggml_quants.h);
    # the separate whole-envelope count is a nesting invariant, never a
    # substitute for the inner-operation count.
    modes_ok = True
    if _on(regions, "pre_moe_whole"):
        expected_hooks = 2 * regions["pre_moe_hold"]["calls"]
        if arm != "metal":
            # Strict CPU contract: one fused gate/up hook plus one down hook
            # per expert hold.
            modes_ok &= _on(regions, "pre_moe") and \
                regions["pre_moe"]["calls"] == expected_hooks
        else:
            # Mixed CPU/Metal: observed CPU inner hooks PLUS independently
            # verified bypassed gate/up hooks must equal the CPU-equivalent
            # expectation. `execution_qualified` alone is never sufficient.
            ev = bypass_evidence or {}
            observed = int(regions.get("pre_moe", {}).get("calls", 0))
            if ev.get("valid") is True and _on(regions, "pre_moe_hold") \
                    and ev.get("verified_bypassed_experts", 0) >= 0:
                modes_ok &= observed + ev["verified_bypassed_experts"] == expected_hooks
            else:
                modes_ok = False
    if _on(regions, "dec_moe_whole"):
        # On Metal the gu/down CPU hooks are legitimately bypassed when the
        # IQ2 device path consumes the slices; the whole/hold equality is kept.
        parts = ("dec_moe_hold",) if arm == "metal" else \
            ("dec_moe_hold", "dec_moe_gu", "dec_moe_down")
        modes_ok &= all(_on(regions, r) for r in parts)
        c = regions["dec_moe_whole"]["calls"]
        modes_ok &= all(regions[r]["calls"] == c for r in parts)
    add("mode_region_call_relations", modes_ok)

    # Cross-region 4x MoE/attention relations, verify term excluded.
    counts_ok = True
    if _on(regions, "pre_moe_whole"):
        attn = regions.get("pre_attn", {}).get("calls", 0) + \
            regions.get("pre_attn_sgemm", {}).get("calls", 0)
        moe = regions["pre_moe_whole"]["calls"]
        counts_ok &= attn > 0 and moe % LAYERS == 0 and moe == 4 * attn
    if _on(regions, "dec_moe_whole"):
        da = regions.get("dec_attn", {}).get("calls", 0)
        moe = regions["dec_moe_whole"]["calls"]
        counts_ok &= da > 0 and moe % LAYERS == 0 and moe == 4 * da
    add("moe_attention_4x_relations", counts_ok)

    # DeltaNet recurrence: decode relation applies; verify excluded.
    dn_ok = True
    if _on(regions, "dec_moe_whole"):
        forwards = int(regions["dec_moe_whole"]["calls"]) // LAYERS
        dn = regions.get("dec_dn_rec", {}).get("calls", 0)
        dn_ok &= (not dn) or dn == DN_LAYERS * forwards
    add("decode_dn_rec_30_per_forward", dn_ok)

    add("iq2_accounting_present", iq2_present)
    return {"kind": kind, "pass": all(c["pass"] for c in checks), "checks": checks,
            "coverage_problems": coverage, "count_problems": counts,
            "legitimate_absent_reasons": dict(LEGITIMATE_ABSENT)}


def assertion_enumeration():
    """Every old r2 assertion (c30d_preflight offline 42 + runtime 15)
    with its R2/R3a ordinary-profile disposition. Static scope record;
    execution fills pass/fail per arm in the runner report."""
    src = [
        "include_order_define_before_st_h",
        "proto_decl_q36_exec_moe_active", "proto_decl_q36_exec_moe_enter",
        "proto_decl_q36_exec_moe_begin", "proto_decl_q36_exec_moe_worker",
        "proto_decl_q36_exec_moe_end",
        "exec_regions_located", "exec_regions_count_19", "exec_enum_order",
        "exec_emit_table_located", "exec_emit_name_order",
        "hook_sites_count_3_in_ggml_quants_h",
        "hook_plain_loop_pair_gq_matmul_act", "hook_plain_loop_pair_gq_matmul2_act",
        "moe_gq_run_closes_decode_envelope", "moe_gq_run_closes_generic_envelope",
        "moe_gq_decode_no_double_own_decode_envelope",
        "decode_hold_region_present", "run_hold_region_present",
        "s1_fallback_region_selector", "phase_hold_regions_distinct",
        "inner_region_selector_present", "inner_region_selector_set_restore_x2",
        "prefill_active_exact_signal", "sgemm_serial_ledger_region",
        "row_blocked_attention_phase_separation",
        "scalar_attention_phase_separation",
        "dn_recurrence_phase_separation", "hook_requires_explicit_region",
        "model_snapshot_is_iq2_xxs", "layers_40", "experts_256_topk_8",
        "moe_intermediate_512", "dn_layers_30", "attn_layers_10",
    ]
    build = ["scratch_build_succeeds", "scratch_build_no_errors",
             "scratch_binary_size_over_500k", "nohook_header_compiles",
             "preprocess_succeeds", "preprocessed_hook_sites_2",
             "preprocessed_hook_owners"]
    runtime = [
        ("rows_at_least_6", "excluded:single-request teacher-forced arms; the six-request serve workload is not rerun"),
        ("instrumented_at_least_1", "applies"),
        ("prefill_present", "applies_with_cache_expectation:present cold, explicitly absent on warm hit"),
        ("decode_present", "applies"),
        ("verify_present", "excluded:speculation disabled in the ordinary E1 profile"),
        ("complete_prefill_decode_verify_row", "excluded:verify excluded above; no ordinary arm claims it"),
        ("category_keys_complete", "applies"),
        ("category_serial_consistent", "applies"),
        ("category_parallel_consistent", "applies_partial:multi-worker>=2 excluded under pinned OMP=1; inequalities apply"),
        ("category_mode_relations", "applies_partial:verify sub-relations excluded (speculation off)"),
        ("category_count_relations", "applies_partial:verify_attn term excluded (speculation off)"),
        ("category_decode_ledger_complete", "excluded:serve per-request timing rows do not exist in the CLI teacher-forced driver"),
        ("category_dn_recurrence", "applies_partial:decode relation applies; verify multiple-of-30 excluded"),
        ("decode_rows_with_four_components", "excluded:same CLI-driver reason as category_decode_ledger_complete"),
        ("decode_overaccount_at_most_5pct_rows", "excluded:same CLI-driver reason; no old EPS/residual rule is altered or claimed"),
    ]
    out = [{"id": i, "group": "offline_source_config_35",
            "disposition": "applies_source_carried"} for i in src]
    out += [{"id": i, "group": "offline_build_7",
             "disposition": "applies_diagnostic_build"} for i in build]
    out += [{"id": i, "group": "runtime_15", "disposition": d} for i, d in runtime]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--kind", required=True, choices=("cold_on", "cold_off", "warm_on"))
    args = ap.parse_args()
    text = args.log.read_text(errors="replace")
    instrumented, regions = parse_exec(text)
    result = reconcile(args.kind, instrumented, regions, parse_events(text),
                       iq2_present="[qwen36 c30e-e1-iq2]" in text)
    result["assertions"] = len(assertion_enumeration())
    print(json.dumps(result, sort_keys=True))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
