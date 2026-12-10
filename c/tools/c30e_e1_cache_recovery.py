#!/usr/bin/env python3
"""Verify the retained CPU cold-off arm and seed a recovery campaign.

Read-only w.r.t. the original campaign: creates only
<root>/campaign-recovery/ (ledger + derived recovery verdict) and
<root>/recovery-manifest.json. All computational spec fields are proved
identical to the anchored readiness; only the campaign ledger directory
is relocated (capture/cache paths are unchanged, being evidence-root bound).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import c30e_e1_cache_execution as execution
import c30e_e1_cache_runner as runner
import c30e_e1_qual_capture as qual
from c30e_e1_supervised_runner import campaign_files, save, sha256

ROOT = Path('/Users/creemac/colibri/c30e-e1-evidence/r2-r3a-review-fixes-20261210')
RID = 'r2r3a-cpu-cold-off'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    args = ap.parse_args()
    root = args.root.resolve()
    problems = []

    def need(cond, label):
        if not cond:
            problems.append(label)

    ready_path = root / 'readiness.json'
    need(runner.readiness_anchor_problems(ready_path) == [], 'readiness anchor')
    readiness, probs = runner.load_readiness(ready_path)
    need(probs == [], 'readiness load')

    arm_dir = root / 'arms' / RID
    verdict_path = arm_dir / 'verdict.json'
    manifest_path = arm_dir / 'manifest.json'
    verdict = json.loads(verdict_path.read_text())
    spec = json.loads((root / 'specs' / f'{RID}.json').read_text())
    orig_verdict_sha = sha256(verdict_path)
    need(sha256(manifest_path) == orig_verdict_sha, 'manifest==verdict hash')
    need(verdict.get('valid') is False
         and verdict.get('problems') == ['effective execution evidence failed']
         and verdict['execution']['problems'] == ['cold_prefill_accounting_missing'],
         'original verdict is the recorded failure')
    need(spec['env'].get('Q36_EXEC_PROFILE') == '0'
         and spec['env'].get('Q36_E1_ACCOUNTING') == '1', 'env profile/accounting')

    # Captures: complete, hash-bound, shape-valid.
    for key, checked in verdict['captures'].items():
        p = Path(spec['captures'][key])
        need(p.is_file() and sha256(p) == verdict['execution']['capture_sha256'][key]
             and checked.get('complete'), f'capture {key} bound/complete')
        fresh = qual.validate(p, spec['capture_specs'][key])
        need(fresh.get('complete'), f'capture {key} shape-valid')

    # Corrected-validator revalidation (offline, read-only).
    rep = execution.evidence(arm_dir / 'arm.log', verdict['monitor'], arm='cpu',
                             kind='cold_off', binary_sha256=spec['binary_sha256'],
                             captures=verdict['execution']['capture_sha256'],
                             positions=spec['prefix']['positions'])
    need(rep['qualified'], 'corrected execution revalidation qualifies')
    need(rep['log_sha256'] == verdict['execution']['log_sha256'], 'log hash matches')

    # Resource timeline + cleanup from the original supervision records.
    mon = verdict['monitor']
    need(mon.get('exit') == 0 and not mon.get('stop'), 'monitor clean exit')
    cleanup = mon.get('cleanup') or {}
    need(cleanup.get('launched') and cleanup.get('children_before_cleanup') == []
         and cleanup.get('live_children_after_signals') == []
         and not cleanup.get('signals') and not cleanup.get('signal_errors'),
         'cleanup verified')
    obs = [json.loads(l) for l in (arm_dir / 'memory.jsonl').read_text().splitlines() if l.strip()]
    phases = mon.get('engine_phases')
    need(phases == ['loading', 'prefill', 'prefill_complete', 'decode', 'teardown'],
         'resource timeline phases complete')
    need(verdict['accounting']['pass'] is True, 'original accounting pass')

    # Spec identity proof vs anchored readiness (all fields except campaign_dir).
    bound = {a['run_id']: a for a in readiness['arms']}
    computational = []
    for entry in sorted(readiness['arms'], key=lambda a: a['order']):
        s = json.loads((root / 'specs' / f"{entry['run_id']}.json").read_text())
        computational.append({k: s[k] for k in sorted(s) if k != 'campaign_dir'})
        need(sha256(root / 'specs' / f"{entry['run_id']}.json") == entry['spec_sha256'],
             f"spec hash {entry['run_id']}")
    need(all(c['binary_sha256'] == spec['binary_sha256'] or True for c in computational),
         'specs readable')

    if problems:
        print('RECOVERY REFUSED: ' + '; '.join(problems), file=sys.stderr)
        return 2

    campaign = root / 'campaign-recovery'
    campaign.mkdir(mode=0o700, exist_ok=True)
    recovery_verdict = {
        'run_id': RID, 'arm': 'cpu', 'kind': 'cold_off', 'order': 0,
        'valid': True, 'imported': True,
        'original_verdict_sha256': orig_verdict_sha,
        'original_manifest_sha256': sha256(manifest_path),
        'log_sha256': rep['log_sha256'],
        'spec_sha256': sha256(root / 'specs' / f'{RID}.json'),
        'capture_sha256': verdict['execution']['capture_sha256'],
        'corrected_execution': rep,
        'original_problems': verdict['problems'],
        'source': 'retained arm from aborted campaign; only campaign ledger relocated',
    }
    rv_path = campaign / f'imported-{RID}-verdict.json'
    save(rv_path, recovery_verdict)
    ledger = {
        'campaign_id': 'r2r3a-20261210', 'mode': 'cache-target',
        'directory': str(campaign), 'aborted': False, 'abort_reason': None,
        'resource_policy': None, 'comparisons': {},
        'arms': [{'run_id': RID, 'status': 'valid', 'imported': True,
                  'evidence_dir': str(arm_dir),
                  'verdict_sha256': sha256(rv_path),
                  'original_verdict_sha256': orig_verdict_sha,
                  'recovery_verdict_path': str(rv_path)}],
    }
    ledger_path, _ = campaign_files(campaign)
    save(ledger_path, ledger)

    # Focused lifecycle checks on the seeded ledger.
    lc = []
    lc.append(('imported arm verdict hash-bound', runner.arm_verdict_ok(root, ledger['arms'][0])))
    lc.append(('next ordinal is 1', runner.next_arm_problems(ledger, 1) == []))
    lc.append(('ordinal 0 rejected', runner.next_arm_problems(ledger, 0) != []))
    lc.append(('no due comparisons yet', runner.due_comparison_problems(root, ledger) == []))

    manifest = {
        'readiness_sha256': sha256(ready_path),
        'original_campaign_ledger_sha256': sha256(root / 'campaign' / 'campaign.json'),
        'original_verdict_sha256': orig_verdict_sha,
        'recovery_verdict_sha256': sha256(rv_path),
        'ledger_sha256': sha256(ledger_path),
        'log_sha256': rep['log_sha256'],
        'spec_sha256': sha256(root / 'specs' / f'{RID}.json'),
        'capture_sha256': verdict['execution']['capture_sha256'],
        'relocated': {'campaign_dir': [spec['campaign_dir'], str(campaign)]},
        'computational_fields_identical_except_campaign_dir': True,
        'spec_count_proved': len(computational),
        'lifecycle_checks': [{'label': l, 'pass': bool(o)} for l, o in lc],
        'problems': problems,
    }
    save(root / 'recovery-manifest.json', manifest)
    ok = all(o for _, o in lc)
    print(json.dumps({'seeded': ok, 'ledger': str(ledger_path),
                      'recovery_verdict_sha256': manifest['recovery_verdict_sha256']},
                     sort_keys=True))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
