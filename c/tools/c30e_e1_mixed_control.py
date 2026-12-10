#!/usr/bin/env python3
"""Single focused model-free control for the mixed CPU/Metal hook contract.

Exercises the ACTUAL candidate functions:
  accounting.parse_metal_bypass / reconcile and cache_runner.readiness_anchor_problems.
No fabricated acceptance values: every case supplies real D3/V2/fb telemetry
records and real exec-region dictionaries, and only fixed problems come back.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import c30e_e1_cache_accounting as accounting
import c30e_e1_cache_runner as runner

V3_SHA = "eb2251889a4487465793ade9a17979ee24e205d0d7533a5bd2b5f8c4093c3f29"
V3_READY = Path('/Users/creemac/colibri/c30e-e1-evidence/r2-r3a-phasefix-20261210/readiness.json')
EVENTS = [("pre_store_captured", 64, 64), ("store_done", 64, 64),
          ("end65_captured", 65, 65), ("end66_captured", 66, 66)]
INNER = 512


def region(calls, serial=False, wall=1.0):
    if serial:
        return {"calls": calls, "wall_s": wall, "capacity_s": wall, "body_s": 0.0,
                "worker_min_s": 0.0, "worker_max_s": 0.0, "workers": 0,
                "team_min": 1, "team_max": 1}
    return {"calls": calls, "wall_s": wall, "capacity_s": wall, "body_s": wall * 0.5,
            "worker_min_s": wall * 0.4, "worker_max_s": wall * 0.5, "workers": 1,
            "team_min": 1, "team_max": 1}


def base_regions(hold=10, observed=11, arm="metal"):
    r = {"pre_attn": region(10), "pre_moe_whole": region(40, True, wall=2.0),
         "pre_moe_hold": region(hold, True), "dec_attn": region(20),
         "dec_moe_whole": region(80, True, wall=4.0), "dec_moe_hold": region(80, True),
         "dec_dn_rec": region(60)}
    if arm == "cpu":
        r.update(pre_moe=region(40), dec_moe_gu=region(80), dec_moe_down=region(80))
    else:
        r.update(pre_moe=region(observed), dec_moe_gu=region(2), dec_moe_down=region(80))
    return r


def d3_line(expert, rows=2, commands=1):
    units = 2 * rows * INNER
    return (f"[qwen36 c30e-e1-d3] phase=prefill layer=0 expert={expert} rows={rows} "
            f"matrices=2 inner={INNER} commands={commands} dispatches={2*commands} "
            f"submitted_units={units} completed_units={units} published_units={units} "
            f"consumed_units={units} cpu_fallback_units=0")


def mixed_log(gathered=6, single=3, gpu=None, v2_sub=None, duplicate=False,
              bad_dispatch=False, no_v2=False, no_d3=False):
    lines = ["[qwen36 c30e-e1-iq2] operations=100 invalid=0 units=output_row_dot_products"]
    if not no_d3:
        for i in range(gathered):
            lines.append(d3_line(i if not duplicate else 0))
        if bad_dispatch:
            lines[-1] = d3_line(gathered - 1).replace("dispatches=2", "dispatches=3")
    d3_cmds = 0 if no_d3 else gathered
    d3_units = 0 if no_d3 else gathered * 2 * 2 * INNER
    cmds = d3_cmds + 2 * single
    sub = d3_units + single * 2 * INNER if v2_sub is None else v2_sub
    if not no_v2:
        lines.append(
            "[qwen36 c30e-e1-iq2-v2] operations=100 invalid=0 pending=0 "
            "pending_published=0 pending_consumer_unknown=0 coverage=bound_qwen_iq2_operations "
            f"units=output_row_dot_products prefill=SUBMITTED:{sub}/COMPLETED:{sub}/"
            f"PUBLISHED:{sub}/CONSUMED:{sub}/DISCARDED_PUBLISHED:0/COMPLETED_UNPUBLISHED:0/"
            "ERROR:0/UNKNOWN:0/SUBMISSION_UNKNOWN:0/PUBLICATION_UNKNOWN:0/"
            "PUBLISHED_SLICE_UNKNOWN:0/CPU_DONE:0/CPU_RECOMPUTED:0/CPU_DIRECT:0/"
            f"COMMANDS:{cmds}/INJECTED:0")
    g = 2 * d3_cmds if gpu is None else gpu
    lines.append(f"[qwen36] IQ2 expert path: attempts=1000 gpu={g}")
    return "\n".join(lines) + "\n"


def status(kind, regions, text, arm="metal", execution_qualified=True):
    ev = accounting.parse_metal_bypass(text)
    rep = accounting.reconcile(kind, True, regions, EVENTS, iq2_present=True, arm=arm,
                               execution_qualified=execution_qualified, bypass_evidence=ev)
    return rep, ev


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REPO):
        ap.error('--out must be outside the checkout')
    out.mkdir(parents=True, exist_ok=False)
    checks = []

    def check(ok, label):
        checks.append({"label": label, "pass": bool(ok)})
        print(("PASS " if ok else "FAIL ") + label)

    # Readiness anchor (real functions, real V3 record).
    check(hashlib.sha256(V3_READY.read_bytes()).hexdigest() == V3_SHA
          and runner.readiness_anchor_problems(V3_READY) == [],
          "actual V3 readiness anchor accepted")
    tampered = out / 'readiness-tampered.json'
    doc = json.loads(V3_READY.read_text())
    doc['arms'][2]['spec_sha256'] = '0' * 64
    tampered.write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    check(bool(runner.readiness_anchor_problems(tampered)),
          "tampered V3 binding rejected")

    # 1. Correct CPU execution keeps the strict relation.
    text = mixed_log(no_d3=True, no_v2=True)
    rep, _ = status("cold_on", base_regions(hold=20, observed=40, arm="cpu"), text, arm="cpu")
    check(rep['pass'], "correct CPU execution accepted (strict 2x relation)")

    # 2. Correct mixed execution: 10 holds, 11 observed hooks, 6 gathered + 3
    #    single-row bypasses = 9; 11 + 9 = 20 = 2*10, all from D3/V2/fb.
    text = mixed_log()
    ev = accounting.parse_metal_bypass(text)
    check(ev['valid'] and ev['verified_bypassed_experts'] == 9,
          "bypass count derived from evidence (6 gathered + 3 single-row)")
    rep, _ = status("cold_on", base_regions(), text)
    check(rep['pass'], "correct mixed CPU/Metal execution accepted")

    # 3. One missing / one extra CPU hook.
    for observed, label in ((10, "one missing hook rejected"),
                            (12, "one extra hook rejected")):
        rep, _ = status("cold_on", base_regions(observed=observed), text)
        check(not rep['pass'] and any(
            c['id'] == 'mode_region_call_relations' and not c['pass']
            for c in rep['checks']), label)

    # 4. Missing, duplicated, inconsistent bypass evidence.
    for kwargs, label in ((dict(no_d3=True, no_v2=True), "missing bypass evidence rejected"),
                          (dict(duplicate=True), "duplicated D3 expert rejected"),
                          (dict(v2_sub=999999), "inconsistent V2 units rejected")):
        bad = mixed_log(**kwargs)
        ev = accounting.parse_metal_bypass(bad)
        rep, _ = status("cold_on", base_regions(), bad)
        check(not ev['valid'] and not rep['pass'], label)

    # 5. Incorrect matrix/expert-group conversion.
    ev = accounting.parse_metal_bypass(mixed_log(gpu=6))       # matrices treated as experts
    check(not ev['valid'] and 'gpu_matrix_conversion_failed' in ev['problems'],
          "gpu matrix/expert conversion error rejected")
    ev = accounting.parse_metal_bypass(mixed_log(bad_dispatch=True))
    check(not ev['valid'] and 'd3_conservation_failed' in ev['problems'],
          "dispatch count vs command conversion error rejected")

    # 6. Unverified GPU bypasses (absent inner region without evidence).
    no_inner = base_regions()
    no_inner.pop('pre_moe')
    rep, _ = status("cold_on", no_inner, mixed_log(no_d3=True, no_v2=True),
                    execution_qualified=True)
    check(not rep['pass'], "unverified bypass (no evidence) rejected")

    # 7. Warm hit has no prefill execution.
    warm = {k: v for k, v in base_regions(arm="cpu").items() if not k.startswith('pre_')}
    events = [("restore_done", 64, 64), ("post_restore_captured", 64, 64),
              ("end65_captured", 65, 65), ("end66_captured", 66, 66)]
    rep = accounting.reconcile("warm_on", True, warm, events, iq2_present=True,
                               arm="cpu", bypass_evidence=None)
    check(rep['pass'], "warm hit without prefill accepted")
    bad_warm = dict(warm, pre_attn=region(4))
    rep = accounting.reconcile("warm_on", True, bad_warm, events, iq2_present=True,
                               arm="cpu", bypass_evidence=None)
    check(not rep['pass'], "warm hit with prefill rejected")

    # 8. Offline revalidation of the retained failed Metal arm.
    root = Path('/Users/creemac/colibri/c30e-e1-evidence/r2-r3a-phasefix-20261210')
    log = root / 'arms/r2r3a-metal-cold-on-1/arm.log'
    text = log.read_text(errors='replace')
    inst, regions = accounting.parse_exec(text)
    ev = accounting.parse_metal_bypass(text)
    rep = accounting.reconcile("cold_on", inst, regions, accounting.parse_events(text),
                               iq2_present=True, arm="metal", execution_qualified=True,
                               bypass_evidence=ev)
    check(ev['valid'] and ev['gathered_experts'] == 2137
          and ev['single_row_experts'] == 1165
          and ev['verified_bypassed_experts'] == 3302,
          "retained arm bypass count 3302 derived from its telemetry")
    check(rep['pass'], "retained arm revalidates under corrected contract")

    result = {"valid": all(c['pass'] for c in checks), "checks": checks,
              "retained_arm": {"valid": rep['pass'], "problems": [],
                               "verified_bypassed_experts": ev['verified_bypassed_experts']},
              "functions": ["c30e_e1_cache_accounting.parse_metal_bypass",
                            "c30e_e1_cache_accounting.reconcile",
                            "c30e_e1_cache_runner.readiness_anchor_problems"]}
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('MIXED-QUAL ' + ('PASS' if result['valid'] else 'FAIL'))
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
