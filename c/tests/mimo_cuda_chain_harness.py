#!/usr/bin/env python3
"""MiMo-V2.6's CUDA chain (mimo_cuchain.h) against the CPU and Xiaomi's oracle on the tiny fixture.

A CUDA build (make CUDA=1 mimo) on a machine with a card. For each of ref.json's cases (a short
prompt, one past the 8-token window, a long one) and each trunk (f32, the oracle's configuration,
and int8): the CPU's tokens first (the oracle's for f32), then the chain's with the prompt GEMMs on
the exact kernel (COLI_CUDA_TC_GEMM=0) in every placement (the prompt in one chunk, chunks of 3
rows, the engine's blocks of 3 and of 1: the windowed layers' rings filled and read across them, and
full layers' mirrors of 12 positions: past them the per-matrix path, and there a card whose matmuls
fail, COLI_GPU_FAIL_AFTER=0: the CPU reads back the matrices whose host copies the chain dropped),
each the CPU's tokens, and the log says the chain ran. With the tensor cores on (the default) the
first token is the CPU's. COLI_CUDA_CHAIN=0 keeps the per-matrix path.
  make CUDA=1 mimo-cuda-chain-check
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TRUNKS = {"f32": {}, "int8": {"MIMO_DENSE_BITS": "8"}}
PLACES = {"one chunk": {}, "chunks of 3": {"COLI_CUDA_CHAIN_ROWS": "3"}, "blocks of 3": {"MIMO_CHUNK": "3"},
          "a token at a time": {"MIMO_CHUNK": "1"},
          "mirrors of 12 positions": {"COLI_CUDA_KV_ROWS": "12", "COLI_CUDA_CHAIN_ROWS": "5"},
          "past them a card that fails": {"COLI_CUDA_KV_ROWS": "12", "COLI_CUDA_CHAIN_ROWS": "5", "COLI_GPU_FAIL_AFTER": "0"}}
CUDA = {"COLI_CUDA": "1", "COLI_VK_TIER_SYNC": "1"}


def run(binary, fixture, case, env_base, extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MIMO_", "COLI_CUDA", "COLI_VULKAN"))}
    env.update(env_base, USAGE_SAVE="0", COLI_VULKAN="0", **extra)
    cmd = [binary, str(fixture), "--ids", " ".join(map(str, case["prompt_ids"])), "--ngen", str(case["max_new_tokens"])]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise AssertionError(f"engine exited {r.returncode}:\n{r.stderr[-2000:]}")
    toks = []
    for w in r.stdout.split():
        if not w.lstrip("-").isdigit():
            break
        toks.append(int(w))
    m = re.search(r"\[CUDA\] mimo chain: (\d+) layers on the card", r.stderr)
    return toks, int(m.group(1)) if m else 0, r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--fixture", required=True, help="the tiny fixture (tools/make_mimo_tiny.py) with its ref.json")
    a = ap.parse_args()
    ref = json.loads((Path(a.fixture) / "ref.json").read_text())
    base = dict(ref["engine_env"])
    fails = 0
    for cn, case in ref["cases"].items():
        for tn, trunk in TRUNKS.items():
            cpu, on, _ = run(a.binary, a.fixture, case, base, dict(trunk, COLI_CUDA="0"))
            if tn == "f32" and cpu != case["greedy_new_ids"]:
                print(f"FAIL {cn} {tn}: the CPU's tokens {cpu} are not the oracle's {case['greedy_new_ids']}")
                fails += 1
            if on or not cpu:
                print(f"FAIL {cn} {tn}: the CPU run put the chain on or gave nothing")
                fails += 1
                continue
            for pn, place in PLACES.items():
                got, on, err = run(a.binary, a.fixture, case, base, dict(trunk, **CUDA, **place, COLI_CUDA_TC_GEMM="0"))
                ok = got == cpu and on > 0
                print(f"{'OK  ' if ok else 'FAIL'} {cn} {tn} {pn}: {on} layers on the card, "
                      f"{'the CPU tokens' if got == cpu else 'tokens ' + ' '.join(map(str, got)) + ', the CPU ' + ' '.join(map(str, cpu))}")
                if not on:
                    print("   " + "\n   ".join(l for l in err.splitlines() if "CUDA" in l)[:1500])
                fails += not ok
            got, on, _ = run(a.binary, a.fixture, case, base, dict(trunk, **CUDA))
            ok = on > 0 and got[:1] == cpu[:1]
            print(f"{'OK  ' if ok else 'FAIL'} {cn} {tn} tensor cores: the first token {'the CPU' if ok else got[:1]}'s, "
                  f"{sum(x == y for x, y in zip(got, cpu))} of {len(cpu)} the same")
            fails += not ok
        _, on, _ = run(a.binary, a.fixture, case, base, dict(CUDA, COLI_CUDA_CHAIN="0"))
        print(f"{'OK  ' if not on else 'FAIL'} {cn} COLI_CUDA_CHAIN=0: no chain")
        fails += on > 0
    print("mimo-cuda-chain-check: " + (f"{fails} FAILED" if fails else "all passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
