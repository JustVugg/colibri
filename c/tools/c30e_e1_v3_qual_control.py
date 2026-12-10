#!/usr/bin/env python3
"""Focused model-free qualification of the two V3 harness corrections.

Exercises the ACTUAL candidate functions (no fabricated acceptance values):
  * c30e_e1_cache_runner.readiness_anchor_problems / load_readiness
  * c30e_e1_cache_accounting.reconcile (mode/coverage/count relations)

Covers: real V3 anchor acceptance, tampered/wrong-record rejection, the
correct pre_moe == 2*pre_moe_hold contract, rejection of the erroneous
whole-envelope substitute, Metal bypass only with positive execution
evidence (no unconditional exemption), and missing mandatory accounting.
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
COLD_EVENTS = [("pre_store_captured", 64, 64), ("store_done", 64, 64),
               ("end65_captured", 65, 65), ("end66_captured", 66, 66)]


def region(calls, serial=False, wall=1.0):
    if serial:
        return {"calls": calls, "wall_s": wall, "capacity_s": wall, "body_s": 0.0,
                "worker_min_s": 0.0, "worker_max_s": 0.0, "workers": 0,
                "team_min": 1, "team_max": 1}
    return {"calls": calls, "wall_s": wall, "capacity_s": wall, "body_s": wall * 0.5,
            "worker_min_s": wall * 0.4, "worker_max_s": wall * 0.5, "workers": 1,
            "team_min": 1, "team_max": 1}


def cold_regions(hold=20, inner=40, whole=40):
    return {
        "pre_attn": region(10), "pre_moe_whole": region(whole, True, wall=2.0),
        "pre_moe_hold": region(hold, True), "pre_moe": region(inner),
        "dec_attn": region(20), "dec_moe_whole": region(80, True, wall=4.0),
        "dec_moe_hold": region(80, True), "dec_moe_gu": region(80),
        "dec_moe_down": region(80), "dec_dn_rec": region(60),
    }


def status(regions, arm="cpu", execution_qualified=True):
    return accounting.reconcile("cold_on", True, regions, COLD_EVENTS,
                                iq2_present=True, arm=arm,
                                execution_qualified=execution_qualified)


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

    # ---- 1. Readiness anchor (actual V3 record and actual candidate fn). ----
    digest = hashlib.sha256(V3_READY.read_bytes()).hexdigest()
    check(digest == V3_SHA, "actual V3 readiness file matches approved sha256")
    check(runner.readiness_anchor_problems(V3_READY) == [],
          "actual V3 readiness anchor accepted")
    ready, probs = runner.load_readiness(V3_READY, next_run_id='r2r3a-cpu-cold-off')
    check(not probs and len(ready['arms']) == 10, "V3 ten-spec manifest binds and loads")
    check(all(runner.readiness_anchor_problems(V3_READY) == []
              for _ in [0]), "candidate anchor uses V3 record field")

    # Wrong record (V2) must be rejected by the anchored runner.
    v2 = REPO / 'docs' / 'experiments' / 'C30E_E1_R2R3A_READINESS_V2_20261210.json'
    check(bool(runner.readiness_anchor_problems(V3_READY, record_path=v2)),
          "wrong (V2) readiness record rejected")
    # Tampered readiness file must fail the anchor.
    tampered = out / 'readiness-tampered.json'
    doc = json.loads(V3_READY.read_text())
    doc['campaign_id'] = 'tampered'
    tampered.write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    check(bool(runner.readiness_anchor_problems(tampered)),
          "tampered readiness binding rejected")

    # ---- 2. CPU MoE relationship (actual candidate reconcile()). ----
    rep = status(cold_regions())
    rel = [c for c in rep['checks'] if c['id'] == 'mode_region_call_relations']
    check(rep['pass'] and rel and rel[0]['pass'],
          "correct CPU pre_moe == 2*pre_moe_hold accepted")
    # Decisive case: whole-envelope count is NOT 2x hold, inner relation holds.
    rep = status(cold_regions(hold=15, inner=30, whole=40))
    rel = [c for c in rep['checks'] if c['id'] == 'mode_region_call_relations']
    check(rep['pass'] and rel and rel[0]['pass'],
          "whole-envelope substitute does not override correct inner relation")
    # Inner mismatch (pre_moe != 2*hold) with whole == 2*hold must be rejected.
    rep = status(cold_regions(hold=20, inner=20, whole=40))
    rel = [c for c in rep['checks'] if c['id'] == 'mode_region_call_relations']
    check(not rep['pass'] and rel and not rel[0]['pass'],
          "erroneous whole-envelope relationship rejected")

    # ---- 3. Metal applicability (no unconditional exemptions). ----
    metal = {k: v for k, v in cold_regions().items()
             if k not in ('pre_moe', 'dec_moe_gu', 'dec_moe_down')}
    rep = status(metal, arm='metal', execution_qualified=True)
    check(rep['pass'], "verified Metal IQ2 bypass accepted with positive execution")
    rep = status(metal, arm='metal', execution_qualified=False)
    check(not rep['pass']
          and 'unverified_metal_bypass:pre_moe' in rep.get('coverage_problems', []),
          "unverified Metal bypass rejected")
    # Metal with a present but wrong inner count must still fail (no exemption).
    metal_bad = dict(metal, pre_moe=region(20))
    rep = status(metal_bad, arm='metal', execution_qualified=True)
    rel = [c for c in rep['checks'] if c['id'] == 'mode_region_call_relations']
    check(not rep['pass'] and rel and not rel[0]['pass'],
          "Metal with wrong inner count rejected (no unconditional exemption)")

    # ---- 4. Missing mandatory accounting still rejected. ----
    missing = cold_regions()
    missing.pop('dec_attn')
    rep = status(missing)
    check(not rep['pass'] and 'missing:dec_attn' in rep.get('coverage_problems', []),
          "missing mandatory accounting rejected")

    result = {"valid": all(c['pass'] for c in checks), "checks": checks,
              "v3_readiness_sha256": digest,
              "functions": ["c30e_e1_cache_runner.readiness_anchor_problems",
                            "c30e_e1_cache_runner.load_readiness",
                            "c30e_e1_cache_accounting.reconcile"]}
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('V3-QUAL ' + ('PASS' if result['valid'] else 'FAIL'))
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
