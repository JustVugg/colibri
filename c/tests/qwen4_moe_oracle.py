#!/usr/bin/env python3
"""Official Qwen4Moe layer/logit oracle, including four wrong-row mutations.

Run after tools/make_qwen4_moe_tiny.py; requires its optional dependencies.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fixture', required=True, type=Path)
    a = ap.parse_args()
    fixture = a.fixture.resolve()
    ref = json.loads((fixture / 'ref.json').read_text())
    sections = []
    for i in range(4):
        sections.append((f'layer_{i}', ref['prefill_values'][f'layer_{i}']))
        if i < 3:
            sections.append((f'mix_{i+1}', ref['prefill_values'][f'mix_{i+1}']))
    sections.append(('logits', ref['prefill_values']['logits']))
    expected = np.concatenate([values for _, values in sections]).astype('float32')
    env = dict(os.environ, OMP_NUM_THREADS='2', Q38_NATIVE_BF16='0', GQ_EXACT='1',
               Q38_TRUNK_CPU_INT8='0', Q38_TRUNK_MIN_KB='1024', COLI_TEMP='0', NOSTREAM='1', USAGE_SAVE='0')
    suffix = '.exe' if os.name == 'nt' else ''
    runner = HERE / ('tests/qwen4_moe_layers' + suffix)
    with tempfile.TemporaryDirectory(prefix='qwen4-oracle-') as work:
        work = Path(work)
        def run(gguf, label):
            output = work / (label + '.bin')
            subprocess.run([str(runner), str(fixture), str(gguf), str(output)],
                           env=env, check=True, timeout=120)
            got = np.fromfile(output, dtype='float32')
            if got.shape != expected.shape:
                raise ValueError(f"{label}: expected {expected.shape} values, got {got.shape}")
            return got
        for source in ('-', fixture / 'fused.gguf'):
            got = run(source, 'normal')
            start = 0
            for name, values in sections:
                end = start + len(values)
                error = float(np.max(np.abs(got[start:end] - expected[start:end])))
                print(f'{source}: {name}: max_abs={error:.9g}')
                start = end
            # 5e-7: the attention mixes come out of a few chained float32 steps whose rounding follows the
            # compiler and the vector width (1.8e-7 at most on the fixture's first box, 2.4e-7 with
            # gcc 15.2 on AVX2); the weakest row-offset mutation below moves them by 3.4e-5
            np.testing.assert_allclose(got, expected, atol=5e-7, rtol=1e-6)
        # Exercise the engine's own greedy/numeric gate for both containers.
        # Older fixture directories contain an absolute link to their original location.
        # Build the engine's link from the same file that the layer check opened.
        linked = work / 'gguf-link'
        linked.mkdir()
        (linked / 'config.json').write_bytes((fixture / 'config.json').read_bytes())
        (linked / 'gguf.json').write_text(json.dumps({'gguf': str(fixture / 'fused.gguf')}))
        for snap in (fixture, linked):
            subprocess.run([str(HERE / ('qwen38' + suffix)), '4', '8', str(fixture / 'ref.json')],
                           env=dict(env, SNAP=str(snap)), check=True, timeout=120)
        # Rotate by one row inside each fused tensor. Shapes stay valid; a bounds
        # check cannot catch this. Each mutation must fail the official numeric gate.
        import gguf
        original = fixture / 'fused.gguf'
        reader = gguf.GGUFReader(original)
        for name in ('hc_attn_down_inject', 'hc_ffn_down_inject', 'attn_qkv_gate', 'ssm_beta_alpha'):
            tensor = next(t for t in reader.tensors if t.name == f'blk.0.{name}.weight')
            bad = work / (name + '.gguf')
            data = bytearray(original.read_bytes())
            moved = np.roll(tensor.data, 1, axis=0).tobytes()
            data[tensor.data_offset:tensor.data_offset + len(moved)] = moved
            bad.write_bytes(data)
            got = run(bad, name)
            if np.allclose(got, expected, atol=1e-7, rtol=1e-6):
                raise ValueError(f'undetected row offset: {name}')
            print(f'wrong-row mutation detected: {name}')
    print('Qwen4Moe: official layers/logits, greedy and four row-offset mutations passed')


if __name__ == '__main__':
    main()
