#!/usr/bin/env python3
"""A/B a generated tiny fixture's PLE cache; record a validated experiment manifest.

Build tests/qwen38_ple_cache_bench first. Each process warms up one request,
then measures 8 requests of 64 greedy decode steps. No network or model download.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from experiment_manifest import validate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fixture', required=True, type=Path)
    ap.add_argument('--hardware-json', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--cache-mb', type=int, default=1)
    a = ap.parse_args()
    if a.runs < 3 or a.cache_mb < 1:
        ap.error('at least 3 runs and a positive cache budget are required')
    a.out.mkdir(parents=True, exist_ok=True)
    fixture = a.fixture.resolve()
    binary = HERE / ('tests/qwen38_ple_cache_bench.exe' if os.name == 'nt' else 'tests/qwen38_ple_cache_bench')
    commit = subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], text=True).strip()
    env = {k: v for k, v in os.environ.items() if not k.startswith(('Q38_', 'COLI_', 'QT_'))}
    env.update(OMP_NUM_THREADS='2', Q38_NATIVE_BF16='0', Q38_PREFILL_BATCH='1', Q38_PLE_COALESCE='1')
    raw = {'baseline': [], 'trial': []}
    for i in range(a.runs):
        for arm in (('baseline', 'trial') if i % 2 == 0 else ('trial', 'baseline')):
            budget = 0 if arm == 'baseline' else a.cache_mb
            wall, mono = time.time(), time.monotonic()
            p = subprocess.run([str(binary), str(fixture)], env=dict(env, Q38_PLE_CACHE_MB=str(budget)),
                               text=True, capture_output=True, check=True, timeout=120)
            record = json.loads(p.stdout)
            record.update(wall_start=wall, wall_elapsed=time.time()-wall, monotonic_elapsed=time.monotonic()-mono)
            if abs(record['wall_elapsed'] - record['monotonic_elapsed']) >= .1:
                raise RuntimeError('wall and monotonic clocks disagree')
            (a.out / f'{arm}-{i}.log').write_text(p.stderr)
            raw[arm].append(record)
    if len({r['hash'] for runs in raw.values() for r in runs}) != 1:
        raise ValueError('logit/token bits changed')
    manifest = dict(version=1, hypothesis='A model-owned PLE row cache avoids repeated row reads across requests.',
        commit=commit, model='generated tiny '+json.loads((fixture/'config.json').read_text())['model_type'],
        command=shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        prompt_hash=hashlib.sha256(b'[1,3,4,5,6]').hexdigest(),
        hardware=json.loads(a.hardware_json.read_text()), warmup_runs=1, changed_variables=['Q38_PLE_CACHE_MB'])
    for arm in raw:
        path = (a.out / f'{arm}.json').resolve()
        path.write_text(json.dumps(raw[arm], indent=2)+'\n')
        samples = [r['tok_s'] for r in raw[arm]]
        manifest[arm] = dict(config=dict(Q38_PLE_CACHE_MB=0 if arm=='baseline' else a.cache_mb,
            OMP_NUM_THREADS=2, Q38_NATIVE_BF16=0, Q38_PREFILL_BATCH=1, Q38_PLE_COALESCE=1),
            samples=dict(tok_s=samples), median_tok_s=statistics.median(samples),
            quality=dict(method='bit-exact hash of each greedy token and full logits across 8 reset requests', passed=True),
            evidence=dict(uri=path.as_uri(), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    ratio=manifest['trial']['median_tok_s']/manifest['baseline']['median_tok_s']
    manifest['outcome']='improvement' if ratio>1.05 else 'regression' if ratio<.95 else 'no-change'
    print(validate(manifest))
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__ == '__main__':
    main()
