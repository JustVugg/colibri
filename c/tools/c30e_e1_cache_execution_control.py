#!/usr/bin/env python3
"""Focused model-free control for the CPU/Metal prefill-accounting condition.

- CPU cold with legitimately absent IQ2 prefill counters qualifies
  (Q36_EXEC_PROFILE=0, Q36_E1_ACCOUNTING=1 semantics, as in the retained arm).
- Metal cold with missing mandatory prefill accounting still fails.
- The retained failed CPU cold-off arm is revalidated offline against its
  original log/monitor/captures (read-only; original verdict untouched).
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import c30e_e1_cache_controls as cc
import c30e_e1_cache_execution as execution

METAL_PHASES = ['loading', 'registration', 'registered', 'prefill',
                'prefill_complete', 'decode', 'teardown']
CPU_PHASES = ['loading', 'prefill', 'prefill_complete', 'decode', 'teardown']
RETAINED_ROOT = Path('/Users/creemac/colibri/c30e-e1-evidence/r2-r3a-review-fixes-20261210')


def drop_prefill_token(text):
    return re.sub(r'prefill=GPU:\d+/CPU:\d+/DISCARDED_GPU:\d+ ', '', text)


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
        checks.append({'label': label, 'pass': bool(ok)})
        print(('PASS ' if ok else 'FAIL ') + label)

    cpu_log = drop_prefill_token(cc.execution_log('cold_on', 'cpu'))
    rep = execution.evidence(cc.Log(cpu_log), cc.monitor_for(CPU_PHASES),
                             arm='cpu', kind='cold_off',
                             binary_sha256='b' * 64, captures={'pre': 'a' * 64},
                             positions=66)
    check(rep['qualified'], 'cpu cold with absent prefill IQ2 counters qualifies')

    metal_log = drop_prefill_token(cc.execution_log('cold_on', 'metal'))
    rep = execution.evidence(cc.Log(metal_log), cc.monitor_for(METAL_PHASES),
                             arm='metal', kind='cold_on',
                             binary_sha256='b' * 64, captures={'pre': 'a' * 64},
                             positions=66)
    check(not rep['qualified'] and 'cold_prefill_accounting_missing' in rep['problems'],
          'metal cold missing prefill accounting still fails')

    # Offline revalidation of the retained arm (read-only inputs).
    arm_dir = RETAINED_ROOT / 'arms' / 'r2r3a-cpu-cold-off'
    verdict = json.loads((arm_dir / 'verdict.json').read_text())
    spec = json.loads((RETAINED_ROOT / 'specs' / 'r2r3a-cpu-cold-off.json').read_text())
    check(spec['env'].get('Q36_EXEC_PROFILE') == '0'
          and spec['env'].get('Q36_E1_ACCOUNTING') == '1',
          'retained arm: EXEC_PROFILE OFF, E1_ACCOUNTING ON')
    rep = execution.evidence(
        arm_dir / 'arm.log', verdict['monitor'], arm='cpu', kind='cold_off',
        binary_sha256=spec['binary_sha256'],
        captures=verdict['execution']['capture_sha256'], positions=66)
    check(rep['qualified'],
          'retained cpu cold-off arm revalidates under corrected validator')
    check(rep['log_sha256'] == verdict['execution']['log_sha256'],
          'revalidation used the original owned log')

    result = {'valid': all(c['pass'] for c in checks), 'checks': checks,
              'retained_arm': {'qualified': rep['qualified'],
                               'problems': rep['problems'],
                               'log_sha256': rep['log_sha256']}}
    (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('EXECUTION-CONTROL ' + ('PASS' if result['valid'] else 'FAIL'))
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
